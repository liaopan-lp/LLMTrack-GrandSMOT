# Copyright (c) OpenMMLab. All rights reserved.
import os
import os.path as osp
import shutil
import tempfile
from collections import defaultdict
from typing import List, Optional, Union

import numpy as np
import torch

try:
    import trackeval
except ImportError:
    trackeval = None
from mmengine.dist import (all_gather_object, barrier, broadcast,
                           broadcast_object_list, get_dist_info,
                           is_main_process)
from mmengine.logging import MMLogger

from mmdet.registry import METRICS, TASK_UTILS
from .base_video_metric import BaseVideoMetric


def get_tmpdir() -> str:
    """return the same tmpdir for all processes."""
    rank, world_size = get_dist_info()
    MAX_LEN = 512
    # 32 is whitespace
    dir_tensor = torch.full((MAX_LEN, ), 32, dtype=torch.uint8)
    if rank == 0:
        tmpdir = tempfile.mkdtemp()
        tmpdir = torch.tensor(bytearray(tmpdir.encode()), dtype=torch.uint8)
        dir_tensor[:len(tmpdir)] = tmpdir
    broadcast(dir_tensor, 0)
    tmpdir = dir_tensor.cpu().numpy().tobytes().decode().rstrip()
    return tmpdir


@METRICS.register_module()
class CustomMOTChallengeMetric(BaseVideoMetric):
    """Evaluation metrics for MOT Challenge.

    Args:
        metric (str | list[str]): Metrics to be evaluated. Options are
            'HOTA', 'CLEAR', 'Identity'.
            Defaults to ['HOTA', 'CLEAR', 'Identity'].
        outfile_prefix (str, optional): Path to save the formatted results.
            Defaults to None.
        track_iou_thr (float): IoU threshold for tracking evaluation.
            Defaults to 0.5.
        benchmark (str): Benchmark to be evaluated. Defaults to 'MOT17'.
        format_only (bool): If True, only formatting the results to the
            official format and not performing evaluation. Defaults to False.
        postprocess_tracklet_cfg (List[dict], optional): configs for tracklets
            postprocessing methods. `InterpolateTracklets` is supported.
            Defaults to []
            - InterpolateTracklets:
                - min_num_frames (int, optional): The minimum length of a
                    track that will be interpolated. Defaults to 5.
                - max_num_frames (int, optional): The maximum disconnected
                    length in a track. Defaults to 20.
                - use_gsi (bool, optional): Whether to use the GSI (Gaussian-
                    smoothed interpolation) method. Defaults to False.
                - smooth_tau (int, optional): smoothing parameter in GSI.
                    Defaults to 10.
        collect_device (str): Device name used for collecting results from
            different ranks during distributed training. Must be 'cpu' or
            'gpu'. Defaults to 'cpu'.
        prefix (str, optional): The prefix that will be added in the metric
            names to disambiguate homonymous metrics of different evaluators.
            If prefix is not provided in the argument, self.default_prefix
            will be used instead. Default: None
    Returns:
    """
    TRACKER = 'default-tracker'
    allowed_metrics = ['HOTA', 'CLEAR', 'Identity']
    allowed_benchmarks = ['MOT15', 'MOT16', 'MOT17', 'MOT20', 'DanceTrack']
    default_prefix: Optional[str] = 'motchallenge-metric'

    def __init__(self,
                 ann_file: Optional[str] = None,
                 gt_folder: Optional[str] = None,
                 metric: Union[str, List[str]] = ['HOTA', 'CLEAR', 'Identity'],
                 outfile_prefix: Optional[str] = None,
                 track_iou_thr: float = 0.5,
                 benchmark: str = 'MOT17',
                 split_to_eval: str = 'test',
                 format_only: bool = False,
                 use_postprocess: bool = False,
                 postprocess_tracklet_cfg: Optional[List[dict]] = [],
                 collect_device: str = 'cpu',
                 prefix: Optional[str] = None) -> None:
        super().__init__(collect_device=collect_device, prefix=prefix)
        if trackeval is None:
            raise RuntimeError(
                'trackeval is not installed,'
                'please install it by: pip install'
                'git+https://github.com/JonathonLuiten/TrackEval.git'
                'trackeval need low version numpy, please install it'
                'by: pip install -U numpy==1.23.5')
        if isinstance(metric, list):
            metrics = metric
        elif isinstance(metric, str):
            metrics = [metric]
        else:
            raise TypeError('metric must be a list or a str.')
        for metric in metrics:
            if metric not in self.allowed_metrics:
                raise KeyError(f'metric {metric} is not supported.')
        self.metrics = metrics
        self.format_only = format_only
        if self.format_only:
            assert outfile_prefix is not None, 'outfile_prefix must be not'
            'None when format_only is True, otherwise the result files will'
            'be saved to a temp directory which will be cleaned up at the end.'
        self.use_postprocess = use_postprocess
        self.postprocess_tracklet_cfg = postprocess_tracklet_cfg.copy()
        self.postprocess_tracklet_methods = [
            TASK_UTILS.build(cfg) for cfg in self.postprocess_tracklet_cfg
        ]
        assert benchmark in self.allowed_benchmarks
        self.benchmark = benchmark
        self.track_iou_thr = track_iou_thr
        self.ann_file = ann_file
        self.gt_folder = gt_folder
        self.split_to_eval = split_to_eval
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.tmp_dir.name = get_tmpdir()
        self.seq_info = defaultdict(
            lambda: dict(seq_length=-1, gt_tracks=[], pred_tracks=[]))
        self.gt_dir = self._get_gt_dir()
        self.pred_dir = self._get_pred_dir(outfile_prefix)
        self.seqmap = osp.join(self.pred_dir, 'videoseq.txt')
        with open(self.seqmap, 'w') as f:
            f.write('name\n')

    def __del__(self):
        # To avoid tmpdir being cleaned up too early, because in multiple
        # consecutive ValLoops, the value of `self.tmp_dir.name` is unchanged,
        # and calling `tmp_dir.cleanup()` in compute_metrics will cause errors.
        self.tmp_dir.cleanup()

    def _get_pred_dir(self, outfile_prefix):
        """Get directory to save the prediction results."""
        logger: MMLogger = MMLogger.get_current_instance()

        if outfile_prefix is None:
            outfile_prefix = self.tmp_dir.name
        else:
            if osp.exists(outfile_prefix) and is_main_process():
                logger.info('remove previous results.')
                shutil.rmtree(outfile_prefix)
        pred_dir = osp.join(outfile_prefix, self.TRACKER)
        os.makedirs(pred_dir, exist_ok=True)
        return pred_dir

    def _get_gt_dir(self):
        """Directory for MOT-style gt txt files (one file per sequence)."""
        if self.gt_folder is not None:
            os.makedirs(self.gt_folder, exist_ok=True)
            return osp.abspath(self.gt_folder)
        output_dir = osp.join(self.tmp_dir.name, 'gt')
        os.makedirs(output_dir, exist_ok=True)
        return output_dir

    @staticmethod
    def _seq_name_from_sample(sample: dict) -> str:
        """Stable sequence id for file names (matches PackTrackInputs metainfo)."""
        vid = sample.get('video_id', None)
        if vid is not None:
            return str(int(vid))
        path = sample.get('img_path', '') or ''
        norm = path.replace('\\', '/')
        parts = [p for p in norm.split('/') if p]
        if len(parts) >= 2:
            return parts[-2]
        return 'sequence'

    @staticmethod
    def _tensor_float(x):
        if isinstance(x, torch.Tensor):
            return float(x.detach().cpu())
        return float(x)

    def transform_gt_and_pred(self, img_data_sample: dict, frame_id: int) -> None:
        seq = self._seq_name_from_sample(img_data_sample)
        if 'instances' in img_data_sample:
            gt_instances = img_data_sample['instances']
            gt_tracks = []
            for i in range(len(gt_instances)):
                inst = gt_instances[i]
                if isinstance(inst, dict):
                    bbox = inst['bbox']
                    iid = inst['instance_id']
                    cat = inst['category_id']
                    vis = float(inst.get('visibility', 1.0))
                    mc = inst.get('mot_conf', inst.get('conf', 1.0))
                    if isinstance(mc, (int, np.integer)):
                        mark = int(mc)
                    else:
                        mark = 1 if float(mc) >= 0.5 else 0
                else:
                    bbox = inst.bbox
                    iid = inst.instance_id
                    cat = inst.category_id
                    vis = float(getattr(inst, 'visibility', 1.0))
                    mc = getattr(inst, 'mot_conf', getattr(inst, 'conf', 1.0))
                    if isinstance(mc, (int, np.integer)):
                        mark = int(mc)
                    else:
                        mark = 1 if float(mc) >= 0.5 else 0
                gt_tracks.append(
                    np.array([
                        frame_id + 1,
                        int(iid),
                        float(bbox[0]),
                        float(bbox[1]),
                        float(bbox[2]) - float(bbox[0]),
                        float(bbox[3]) - float(bbox[1]),
                        mark,
                        int(cat),
                        vis,
                    ], dtype=np.float64))
            self.seq_info[seq]['gt_tracks'].extend(gt_tracks)

        assert 'pred_track_instances' in img_data_sample, (
            'Each frame needs `pred_track_instances` (InstanceData) for MOT '
            'evaluation.')
        pred_instances = img_data_sample['pred_track_instances']
        if self.use_postprocess:
            pred_tracks = [
                pred_instances['bboxes'][i]
                for i in range(len(pred_instances['bboxes']))
            ]
        else:
            ids_t = pred_instances['instances_id']
            boxes_t = pred_instances['bboxes']
            scores_t = pred_instances['scores']
            n = len(ids_t)
            pred_tracks = []
            for i in range(n):
                tid = self._tensor_float(ids_t[i])
                x1 = self._tensor_float(boxes_t[i][0])
                y1 = self._tensor_float(boxes_t[i][1])
                x2 = self._tensor_float(boxes_t[i][2])
                y2 = self._tensor_float(boxes_t[i][3])
                sc = self._tensor_float(scores_t[i])
                pred_tracks.append(
                    np.array([
                        frame_id + 1,
                        int(tid),
                        x1,
                        y1,
                        x2 - x1,
                        y2 - y1,
                        sc,
                    ], dtype=np.float64))
        self.seq_info[seq]['pred_tracks'].extend(pred_tracks)

    def process_image(self, data_samples, video_len):

        img_data_sample = data_samples[0].to_dict()
        seq = self._seq_name_from_sample(img_data_sample)
        frame_id = img_data_sample['frame_id']
        if self.seq_info[seq]['seq_length'] == -1:
            self.seq_info[seq]['seq_length'] = video_len
        self.transform_gt_and_pred(img_data_sample, frame_id)

        if frame_id == video_len - 1:
            if self.postprocess_tracklet_cfg:
                info = self.seq_info[seq]
                pred_tracks = np.array(info['pred_tracks'])
                for postprocess_tracklet_methods in \
                        self.postprocess_tracklet_methods:
                    pred_tracks = postprocess_tracklet_methods\
                        .forward(pred_tracks)
                info['pred_tracks'] = pred_tracks
            self._save_one_video_gts_preds(seq)

    def process_video(self, data_samples):

        video_len = len(data_samples)
        seq = None
        for frame_id in range(video_len):
            img_data_sample = data_samples[frame_id].to_dict()
            cur_seq = self._seq_name_from_sample(img_data_sample)
            if seq is None:
                seq = cur_seq
            assert seq == cur_seq, (
                f'Mixed sequences in one video batch: {seq} vs {cur_seq}')
            if self.seq_info[seq]['seq_length'] == -1:
                self.seq_info[seq]['seq_length'] = video_len
            self.transform_gt_and_pred(img_data_sample, frame_id)

        assert seq is not None
        if self.postprocess_tracklet_cfg:
            info = self.seq_info[seq]
            pred_tracks = np.array(info['pred_tracks'])
            for postprocess_tracklet_methods in \
                    self.postprocess_tracklet_methods:
                pred_tracks = postprocess_tracklet_methods \
                    .forward(pred_tracks)
            info['pred_tracks'] = pred_tracks
        self._save_one_video_gts_preds(seq)

    def _save_one_video_gts_preds(self, seq: str) -> None:
        """Save the gt and prediction results."""
        info = self.seq_info[seq]
        # save predictions
        pred_file = osp.join(self.pred_dir, seq + '.txt')

        pred_tracks = info['pred_tracks']

        with open(pred_file, 'wt') as f:
            for tracks in pred_tracks:
                line = '%d,%d,%.3f,%.3f,%.3f,%.3f,%.3f,-1,-1,-1\n' % (
                    tracks[0], tracks[1], tracks[2], tracks[3], tracks[4],
                    tracks[5], tracks[6])
                f.write(line)

        info['pred_tracks'] = []
        # save gts
        if info['gt_tracks']:
            gt_file = osp.join(self.gt_dir, seq + '.txt')
            with open(gt_file, 'wt') as f:
                for tracks in info['gt_tracks']:
                    line = '%d,%d,%d,%d,%d,%d,%d,%d,%.5f\n' % (
                        tracks[0], tracks[1], tracks[2], tracks[3], tracks[4],
                        tracks[5], tracks[6], tracks[7], tracks[8])
                    f.write(line)
            info['gt_tracks'].clear()
        with open(self.seqmap, 'a') as f:
            f.write(seq + '\n')

    def compute_metrics(self, results: list = None) -> dict:
        """Compute the metrics from processed results.

        Args:
            results (list): The processed results of each batch.
                Defaults to None.

        Returns:
            dict: The computed metrics. The keys are the names of the metrics,
            and the values are corresponding results.
        """
        logger: MMLogger = MMLogger.get_current_instance()

        # NOTICE: don't access `self.results` from the method.
        eval_results = dict()

        if self.format_only:
            return eval_results

        eval_config = trackeval.Evaluator.get_default_eval_config()

        pred_dir_tmp = self.pred_dir.rsplit(osp.sep, 1)[0]
        dataset_config = self.get_dataset_cfg(self.gt_dir, pred_dir_tmp)

        evaluator = trackeval.Evaluator(eval_config)
        dataset = [trackeval.datasets.MotChallenge2DBox(dataset_config)]
        metrics = [
            getattr(trackeval.metrics,
                    metric)(dict(
                        METRICS=[metric], THRESHOLD=self.track_iou_thr))
            for metric in self.metrics
        ]
        try:
            output_res, _ = evaluator.evaluate(dataset, metrics)
            combined = output_res['MotChallenge2DBox'][self.TRACKER][
                'COMBINED_SEQ']['pedestrian']
        except Exception as exc:
            logger.error(
                'TrackEval failed. Check gt/pred txt under gt_folder and '
                'outfile_prefix; seq names must match video_id. Error: %s',
                exc)
            raise

        if 'HOTA' in self.metrics:
            logger.info('Evaluating HOTA Metrics...')
            eval_results['HOTA'] = float(np.average(combined['HOTA']['HOTA']))
            eval_results['AssA'] = float(np.average(combined['HOTA']['AssA']))
            eval_results['DetA'] = float(np.average(combined['HOTA']['DetA']))

        if 'CLEAR' in self.metrics:
            logger.info('Evaluating CLEAR Metrics...')
            eval_results['MOTA'] = float(np.average(combined['CLEAR']['MOTA']))
            eval_results['MOTP'] = float(np.average(combined['CLEAR']['MOTP']))
            eval_results['IDSW'] = float(np.average(combined['CLEAR']['IDSW']))
            eval_results['TP'] = float(np.average(combined['CLEAR']['CLR_TP']))
            eval_results['FP'] = float(np.average(combined['CLEAR']['CLR_FP']))
            eval_results['FN'] = float(np.average(combined['CLEAR']['CLR_FN']))
            eval_results['Frag'] = float(
                np.average(combined['CLEAR']['Frag']))
            eval_results['MT'] = float(np.average(combined['CLEAR']['MT']))
            eval_results['ML'] = float(np.average(combined['CLEAR']['ML']))

        if 'Identity' in self.metrics:
            logger.info('Evaluating Identity Metrics...')
            eval_results['IDF1'] = float(
                np.average(combined['Identity']['IDF1']))
            eval_results['IDTP'] = float(
                np.average(combined['Identity']['IDTP']))
            eval_results['IDFN'] = float(
                np.average(combined['Identity']['IDFN']))
            eval_results['IDFP'] = float(
                np.average(combined['Identity']['IDFP']))
            eval_results['IDP'] = float(np.average(combined['Identity']['IDP']))
            eval_results['IDR'] = float(np.average(combined['Identity']['IDR']))

        return eval_results

    def evaluate(self, size: int = 1) -> dict:
        """Evaluate the model performance of the whole dataset after processing
        all batches.

        Args:
            size (int): Length of the entire validation dataset.
                Defaults to None.

        Returns:
            dict: Evaluation metrics dict on the val dataset. The keys are the
            names of the metrics, and the values are corresponding results.
        """
        # wait for all processes to complete prediction.
        barrier()

        # gather seq_info and convert the list of dict to a dict.
        # convert self.seq_info to dict first to make it picklable.
        gathered_seq_info = all_gather_object(dict(self.seq_info))
        all_seq_info = dict()
        for _seq_info in gathered_seq_info:
            all_seq_info.update(_seq_info)
        self.seq_info = all_seq_info

        if is_main_process():
            _metrics = self.compute_metrics()  # type: ignore
            # Add prefix to metric names
            if self.prefix:
                _metrics = {
                    '/'.join((self.prefix, k)): v
                    for k, v in _metrics.items()
                }
            metrics = [_metrics]
        else:
            metrics = [None]  # type: ignore

        broadcast_object_list(metrics)

        # reset the results list
        self.results.clear()
        return metrics[0]

    def get_dataset_cfg(self, gt_folder: str, tracker_folder: str):
        """Get default configs for trackeval.datasets.MotChallenge2DBox.

        Args:
            gt_folder (str): the name of the GT folder
            tracker_folder (str): the name of the tracker folder

        Returns:
            Dataset Configs for MotChallenge2DBox.
        """
        dataset_config = dict(
            # Location of GT data
            GT_FOLDER=gt_folder,
            # Trackers location
            TRACKERS_FOLDER=tracker_folder,
            # Where to save eval results
            # (if None, same as TRACKERS_FOLDER)
            OUTPUT_FOLDER=None,
            # Use self.TRACKER as the default tracker
            TRACKERS_TO_EVAL=[self.TRACKER],
            CLASSES_TO_EVAL=['pedestrian'],
            BENCHMARK=self.benchmark,
            SPLIT_TO_EVAL=self.split_to_eval,
            # Whether tracker input files are zipped
            INPUT_AS_ZIP=False,
            # Whether to print current config
            PRINT_CONFIG=True,
            # Whether to perform preprocessing
            # (never done for MOT15)
            DO_PREPROC=False if self.benchmark == 'MOT15' else True,
            # Tracker files are in
            # TRACKER_FOLDER/tracker_name/TRACKER_SUB_FOLDER
            TRACKER_SUB_FOLDER='',
            # Output files are saved in
            # OUTPUT_FOLDER/tracker_name/OUTPUT_SUB_FOLDER
            OUTPUT_SUB_FOLDER='',
            # Names of trackers to display
            # (if None: TRACKERS_TO_EVAL)
            TRACKER_DISPLAY_NAMES=None,
            # Where seqmaps are found
            # (if None: GT_FOLDER/seqmaps)
            SEQMAP_FOLDER=None,
            # Directly specify seqmap file
            # (if none use seqmap_folder/benchmark-split_to_eval)
            SEQMAP_FILE=self.seqmap,
            # If not None, specify sequences to eval
            # and their number of timesteps
            SEQ_INFO={
                seq: info['seq_length']
                for seq, info in self.seq_info.items()
            },
            GT_LOC_FORMAT='{gt_folder}/{seq}.txt',
            # If False, data is in GT_FOLDER/BENCHMARK-SPLIT_TO_EVAL/ and in
            # TRACKERS_FOLDER/BENCHMARK-SPLIT_TO_EVAL/tracker/
            # If True, the middle 'benchmark-split' folder is skipped for both.
            SKIP_SPLIT_FOL=True,
        )

        return dataset_config
