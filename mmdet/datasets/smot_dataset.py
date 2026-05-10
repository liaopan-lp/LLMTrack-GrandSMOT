# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp
from typing import List, Union
from typing import Any, List, Tuple
import mmengine.fileio as fileio
from mmdet.datasets.api_wrappers import COCO
import copy
from mmdet.registry import DATASETS
from .base_video_dataset import BaseVideoDataset
import json
from collections import defaultdict


@DATASETS.register_module()
class SMOTDataset(BaseVideoDataset):
    """Dataset for SMOT.

    Args:
        visibility_thr (float, optional): The minimum visibility
            for the objects during training. Default to -1.
    """

    METAINFO = {
        'classes':
            ('pedestrian', 'person_on_vehicle', 'car', 'bicycle', 'motorbike',
             'non_mot_vehicle', 'static_person', 'distractor', 'occluder',
             'occluder_on_ground', 'occluder_full', 'reflection', 'crowd', 'person')
    }

    def __init__(self, visibility_thr: float = -1,
                 use_short_cap=False,
                 use_uniform_prompt=True,
                 clean_caption=True,
                 actual_dataset_mode='VG',
                 data_root='',
                 *args, **kwargs):
        self.visibility_thr = visibility_thr
        self.use_short_cap = use_short_cap
        self.use_uniform_prompt = use_uniform_prompt
        self.clean_caption = clean_caption
        self.actual_dataset_mode = actual_dataset_mode
        self.data_root = data_root

        super().__init__(*args, **kwargs, data_root=data_root)

    def parse_data_info(self, raw_data_info: dict) -> Union[dict, List[dict]]:
        """Parse raw annotation to target format. The difference between this
        function and the one in ``BaseVideoDataset`` is that the parsing here
        adds ``visibility`` and ``mot_conf``.

        Args:
            raw_data_info (dict): Raw data information load from ``ann_file``

        Returns:
            Union[dict, List[dict]]: Parsed annotation.
        """
        img_info = raw_data_info['raw_img_info']
        ann_info = raw_data_info['raw_ann_info']
        data_info = {}

        data_info.update(img_info)
        if self.data_prefix.get('img_path', None) is not None:
            img_path = osp.join(self.data_prefix['img_path'],
                                img_info['file_name'])
        else:
            img_path = img_info['file_name']

        if self.data_root:
            if self.test_mode:
                split_dir = (
                    'val' if self.data_prefix.get('img') == 'val' else 'test')
            else:
                split_dir = 'train'
            img_path = osp.join(self.data_root, split_dir, img_path)
        data_info['img_path'] = img_path
        data_info[
            'text'] = 'man. woman. room. boy. girl. dog. table. men. hand. water. hair. white. court. ball. wall. baby. basketball. watch. pool. house. restaurant. right. forest. blood. hall. window. field. barbershop. food. background. male. rink. face. kitchen. city. arm. down. tree. female. left. street. barber. small. knee. inside. skate. tent. back. music. there. side. homeless. customer. swab. bathroom. head. draw. teeth. baseball. road. bicycle.'
        instances = []
        for i, ann in enumerate(ann_info):
            instance = {}

            if (not self.test_mode) and (ann['conf'] <
                                         self.visibility_thr):
                continue
            if ann.get('ignore', False):
                continue
            x1, y1, w, h = ann['bbox']
            inter_w = max(0, min(x1 + w, img_info['width']) - max(x1, 0))
            inter_h = max(0, min(y1 + h, img_info['height']) - max(y1, 0))
            if inter_w * inter_h == 0:
                continue
            if ann['area'] <= 0 or w < 1 or h < 1:
                continue
            if ann['category_id'] not in self.cat_ids:
                continue
            bbox = [x1, y1, x1 + w, y1 + h]

            if ann.get('iscrowd', False):
                instance['ignore_flag'] = 1
            else:
                instance['ignore_flag'] = 0
            instance['bbox'] = bbox
            instance['bbox_label'] = self.cat2label[ann['category_id']]
            instance['instance_id'] = ann['instance_id']
            instance['category_id'] = ann['category_id']
            instance['conf'] = ann['conf']

            # instance['visibility'] = ann['visibility']
            if len(instance) > 0:
                instances.append(instance)
        # if not self.test_mode:
        #     assert len(instances) > 0, f'No valid instances found in ' \
        #                                f'image {data_info["img_path"]}!'
        data_info['instances'] = instances
        return data_info

    def load_data_list(self) -> Tuple[List[dict], List]:
        """Load annotations from an annotation file named as ``self.ann_file``.

        Returns:
            tuple(list[dict], list): A list of annotation and a list of
            valid data indices.
        """

        with fileio.get_local_path(self.ann_file) as local_path:
            self.coco = COCO(local_path)
        # The order of returned `cat_ids` will not
        # change with the order of the classes
        self.cat_ids = self.coco.get_cat_ids(
            cat_names=self.metainfo['classes'])
        self.cat2label = {cat_id: i for i, cat_id in enumerate(self.cat_ids)}
        self.cat_img_map = copy.deepcopy(self.coco.cat_img_map)
        # used in `filter_data`
        self.img_ids_with_ann = set()

        img_ids = self.coco.get_img_ids()
        total_ann_ids = []
        # if ``video_id`` is not in the annotation file, we will assign a big
        # unique video_id for this video.
        single_video_id = 100000
        videos = {}

        # 加载多的那几个标注
        with open(local_path, 'r',encoding='utf-8') as f:
            videos_data = json.load(f)['videos']
        video_dict = {}
        for video_data in videos_data:
            video_dict[video_data['id']] = {}
            video_dict[video_data['id']]['summary'] = video_data['summary']
            video_dict[video_data['id']]['caption'] = video_data['caption']
            video_dict[video_data['id']]['relation'] = video_data['relation']

        for img_id in img_ids:
            raw_img_info = self.coco.load_imgs([img_id])[0]
            raw_img_info['img_id'] = img_id
            if 'video_id' not in raw_img_info:
                single_video_id = single_video_id + 1
                video_id = single_video_id
            else:
                video_id = raw_img_info['video_id']

            if video_id not in videos:
                videos[video_id] = {
                    'video_id': video_id,
                    'images': [],
                    'video_length': 0
                }

            videos[video_id]['video_length'] += 1
            ann_ids = self.coco.get_ann_ids(
                img_ids=[img_id], cat_ids=self.cat_ids)
            raw_ann_info = self.coco.load_anns(ann_ids)
            total_ann_ids.extend(ann_ids)

            parsed_data_info = self.parse_data_info(
                dict(raw_img_info=raw_img_info, raw_ann_info=raw_ann_info))

            if len(parsed_data_info['instances']) > 0:
                self.img_ids_with_ann.add(parsed_data_info['img_id'])

            videos[video_id]['images'].append(parsed_data_info)

        for v_id in videos.keys():
            videos[v_id]['summary'] = video_dict[v_id]['summary']
            videos[v_id]['caption'] = video_dict[v_id]['caption']
            videos[v_id]['relation'] = video_dict[v_id]['relation']

        data_list = [v for v in videos.values()]

        if self.ANN_ID_UNIQUE:
            assert len(set(total_ann_ids)) == len(
                total_ann_ids
            ), f"Annotation ids in '{self.ann_file}' are not unique!"

        del self.coco

        return data_list

    def get_len_per_video(self, idx):
        """Get length of one video.

    Args:
        idx (int): Index of video.

    Returns:
        int (int): The length of the video.
    """
        return len(self.get_data_info(idx)['images'])

    def prepare_data(self, idx) -> Any:
        """Get date processed by ``self.pipeline``. Note that ``idx`` is a
        video index in default since the base element of video dataset is a
        video. However, in some cases, we need to specific both the video index
        and frame index. For example, in traing mode, we may want to sample the
        specific frames and all the frames must be sampled once in a epoch; in
        test mode, we may want to output data of a single image rather than the
        whole video for saving memory.

        Args:
            idx (int): The index of ``data_info``.

        Returns:
            Any: Depends on ``self.pipeline``.
        """
        if isinstance(idx, tuple):
            assert len(idx) == 2, 'The length of idx must be 2: '
            '(video_index, frame_index)'
            video_idx, frame_idx = idx[0], idx[1]
        else:
            video_idx, frame_idx = idx, None
        data_info = self.get_data_info(video_idx)
        if self.test_mode:
            # Support two test_mode: frame-level and video-level
            final_data_info = defaultdict(list)
            if frame_idx is None:
                frames_idx_list = list(range(data_info['video_length']))
            else:
                frames_idx_list = [frame_idx]
            for index in frames_idx_list:
                frame_ann = data_info['images'][index]
                frame_ann['video_id'] = data_info['video_id']
                # Collate data_list (list of dict to dict of list)
                for key, value in frame_ann.items():
                    final_data_info[key].append(value)
                # copy the info in video-level into img-level
                # TODO: the value of this key is the same as that of
                # `video_length` in test mode
                final_data_info['ori_video_length'].append(
                    data_info['video_length'])

            final_data_info['video_length'] = [len(frames_idx_list)
                                               ] * len(frames_idx_list)
            return self.pipeline(final_data_info)
        else:
            # Specify `key_frame_id` for the frame sampling in the pipeline
            final_data_info = defaultdict(list)
            if frame_idx is None:
                frames_idx_list = list(range(data_info['video_length']))
            else:
                frames_idx_list = [frame_idx]

            for index in frames_idx_list:
                frame_ann = data_info['images'][index]
                frame_ann['video_id'] = data_info['video_id']
                # Collate data_list (list of dict to dict of list)
                for key, value in frame_ann.items():
                    final_data_info[key].append(value)
                # copy the info in video-level into img-level
                # TODO: the value of this key is the same as that of
                # `video_length` in test mode
            final_data_info['ori_video_length'].append(
                data_info['video_length'])

            data_info['video_length'] = len(frames_idx_list)
            # print(1)
            # print(data_info)
            try:
                return self.pipeline(data_info)
            except:
                return []
