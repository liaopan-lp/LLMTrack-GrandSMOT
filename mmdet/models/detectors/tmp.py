def predict(self, batch_inputs, batch_data_samples, rescale: bool = True):
    """
    修改后的预测函数，兼容单帧图像批处理和视频序列（TrackDataSample）。
    """
    # ==================================================================== #
    # 1. 判断输入类型：是视频序列还是图像批次
    # ==================================================================== #
    is_video_input = len(batch_data_samples) == 1 and isinstance(
        batch_data_samples[0], TrackDataSample)

    if is_video_input:
        # --- 视频处理逻辑 ---
        track_sample = batch_data_samples[0]
        # 将视频的每一帧作为批处理中的一个样本
        frame_data_samples = track_sample.video_data_samples

        # 输入的 batch_inputs 通常是 (1, T, C, H, W)，T 是帧数
        # 我们需要将其调整为 (T, C, H, W) 以便模型处理
        if batch_inputs.dim() == 5 and batch_inputs.size(0) == 1:
            batch_inputs = batch_inputs.squeeze(0)

        # 从 TrackDataSample 获取适用于所有帧的文本提示
        # 不再使用硬编码的词汇表
        text_prompt_for_video = track_sample.get('text', '')

        # 为每一帧复制相同的文本提示
        text_prompts = [text_prompt_for_video] * len(frame_data_samples)

        # 同样，为每一帧复制其他元数据
        enhanced_prompt = track_sample.get('caption_prompt', None)
        tokens_positive = track_sample.get('tokens_positive', None)

        enhanced_text_prompts = [enhanced_prompt] * len(frame_data_samples)
        tokens_positives = [tokens_positive] * len(frame_data_samples)
        is_rec_tasks = [tokens_positive == -1] * len(frame_data_samples)

        # 将处理目标切换为帧级别的数据样本
        processing_samples = frame_data_samples
    else:
        # --- 原始的图像批处理逻辑 ---
        text_prompts = []
        enhanced_text_prompts = []
        tokens_positives = []
        is_rec_tasks = []
        for data_sample in batch_data_samples:
            text_prompts.append(data_sample.text)
            enhanced_text_prompts.append(data_sample.get('caption_prompt', None))
            tokens_positive = data_sample.get('tokens_positive', None)
            is_rec_tasks.append(tokens_positive == -1)
            tokens_positives.append(tokens_positive)

        # 将处理目标设置为输入的图像批次
        processing_samples = batch_data_samples

    # ==================================================================== #
    # 2. 统一的特征提取和模型推理流程
    #    这部分代码对于视频帧批次和图像批次是通用的
    # ==================================================================== #

    if 'custom_entities' in processing_samples[0]:
        custom_entities = processing_samples[0].custom_entities
    else:
        custom_entities = False

    if len(set(text_prompts)) == 1:
        # 如果所有文本提示都相同（视频情况下总是如此），只计算一次
        _positive_maps_and_prompts = [
                                         self.get_tokens_positive_and_prompts(
                                             text_prompts[0], True, enhanced_text_prompts[0],
                                             tokens_positives[0])
                                     ] * len(processing_samples)
    else:
        _positive_maps_and_prompts = [
            self.get_tokens_positive_and_prompts(
                text_prompt, True, enhanced_text_prompt, tokens_positive)
            for text_prompt, enhanced_text_prompt, tokens_positive in zip(
                text_prompts, enhanced_text_prompts, tokens_positives)
        ]
    token_positive_maps, text_prompts, _, entities = zip(
        *_positive_maps_and_prompts)

    # 提取图像/视频帧的视觉特征
    visual_feats = self.extract_feat(batch_inputs)

    # 处理分块文本提示 (chunked text prompts) 的逻辑保持不变
    if isinstance(text_prompts[0], list):
        assert len(batch_inputs) == 1
        count = 0
        results_list = []
        entities = [[item for lst in entities[0] for item in lst]]

        for b in range(len(text_prompts[0])):
            text_prompts_once = [text_prompts[0][b]]
            token_positive_maps_once = token_positive_maps[0][b]
            text_dict = self.language_model(text_prompts_once)
            if self.text_feat_map is not None:
                text_dict['embedded'] = self.text_feat_map(text_dict['embedded'])

            processing_samples[0].token_positive_map = token_positive_maps_once
            head_inputs_dict, _ = self.forward_transformer(
                copy.deepcopy(visual_feats), text_dict, processing_samples)

            pred_instances = self.bbox_head.predict(
                **head_inputs_dict,
                rescale=rescale,
                batch_data_samples=processing_samples)[0]

            if len(pred_instances) > 0:
                pred_instances.labels += count
            count += len(token_positive_maps_once)
            results_list.append(pred_instances)
        results_list = [results_list[0].cat(results_list)]
    else:
        # 提取文本特征
        text_dict = self.language_model(list(text_prompts))
        if self.text_feat_map is not None:
            text_dict['embedded'] = self.text_feat_map(text_dict['embedded'])

        for i, data_sample in enumerate(processing_samples):
            data_sample.token_positive_map = token_positive_maps[i]

        head_inputs_dict, _ = self.forward_transformer(
            visual_feats, text_dict, processing_samples)

        results_list = self.bbox_head.predict(
            **head_inputs_dict,
            rescale=rescale,
            batch_data_samples=processing_samples)

    # ==================================================================== #
    # 3. 后处理：将预测结果附加到数据样本中
    # ==================================================================== #
    for i, (data_sample, pred_instances, entity, is_rec_task) in enumerate(zip(
            processing_samples, results_list, entities, is_rec_tasks)):
        if len(pred_instances) > 0:
            label_names = []
            for label in pred_instances.labels:
                if is_rec_task:
                    label_names.append(text_prompts[i])
                    continue
                if label >= len(entity):
                    warnings.warn(
                        'The unexpected output indicates an issue with '
                        'named entity recognition. You can try '
                        'setting custom_entities=True and running '
                        'again to see if it helps.')
                    label_names.append('unobject')
                else:
                    label_names.append(entity[label])
            pred_instances.label_names = label_names

            # REC 任务的偏置逻辑保持不变
            if is_rec_task:
                H, W = data_sample.ori_shape
                bias = 0
                if 'left' in data_sample.text:
                    centers = (pred_instances.bboxes[:, 2] + pred_instances.bboxes[:, 0]) / 2 / W
                    bias = bias + (1 - centers) * 0.7 + 1
                if 'right' in data_sample.text:
                    centers = (pred_instances.bboxes[:, 2] + pred_instances.bboxes[:, 0]) / 2 / W
                    bias = bias + centers * 0.7 + 1
                if 'top' in data_sample.text or 'upper' in data_sample.text:
                    centers = (pred_instances.bboxes[:, 3] + pred_instances.bboxes[:, 1]) / 2 / H
                    bias = bias + (1 - centers) * 0.7 + 1
                if 'under' in data_sample.text or 'bottom' in data_sample.text:
                    centers = (pred_instances.bboxes[:, 3] + pred_instances.bboxes[:, 1]) / 2 / H
                    bias = bias + centers * 0.7 + 1

                scores = pred_instances.scores + bias
                scores, inds = torch.sort(scores, descending=True)
                pred_instances.scores = scores
                pred_instances.bboxes = pred_instances.bboxes[inds]
            data_sample.pred_instances = pred_instances
            data_sample.object_query = head_inputs_dict['hidden_states'][-1][i]

        return batch_data_samples