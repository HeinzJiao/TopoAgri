import os
import os.path as osp

class DatasetCatalog(object):

    PROJECT_ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..', '..'))

    DATASETS = {
        'ai4smallfarms_train_with_latent_vertex_heatmap': {
            'data_dir': '../../agricultural_parcel_extraction/AI4SmallFarms_split_0.05',
            'factory': 'LatentVertexHeatmapTrainDataset'
        },
        'ai4smallfarms_test_with_latent_vertex_heatmap': {
            'data_dir': '../../agricultural_parcel_extraction/AI4SmallFarms_split_0.05',
            'factory': 'LatentVertexHeatmapTestDataset'
        },
        'ai4smallfarms_train_with_latent_vertex_heatmap_dualseg': {
            'data_dir': '../../agricultural_parcel_extraction/AI4SmallFarms_split_0.05',
            'factory': 'LatentVertexHeatmapDualSegTrainDataset'
        },
        'ai4smallfarms_test_with_latent_vertex_heatmap_dualseg': {
            'data_dir': '../../agricultural_parcel_extraction/AI4SmallFarms_split_0.05',
            'factory': 'LatentVertexHeatmapDualSegTestDataset'
        },
        'ai4smallfarms_train_with_latent_vertex_heatmap_dualseg_jointlatent': {
            'data_dir': '../../agricultural_parcel_extraction/AI4SmallFarms_split_0.05',
            'factory': 'LatentVertexHeatmapDualSegJointLatentTrainDataset'
        },
        'ai4smallfarms_test_with_latent_vertex_heatmap_dualseg_jointlatent': {
            'data_dir': '../../agricultural_parcel_extraction/AI4SmallFarms_split_0.05',
            'factory': 'LatentVertexHeatmapDualSegJointLatentTestDataset'
        },
        
        'ai4smallfarms_full_train_with_latent_vertex_heatmap': {
            'data_dir': '../AI4SmallFarms',
            'factory': 'LatentVertexHeatmapTrainDataset'
        },
        'ai4smallfarms_full_test_with_latent_vertex_heatmap': {
            'data_dir': '../AI4SmallFarms',
            'factory': 'LatentVertexHeatmapTestDataset'
        },
        'ai4smallfarms_full_train_with_latent_vertex_heatmap_dualseg': {
            'data_dir': '../AI4SmallFarms',
            'factory': 'LatentVertexHeatmapDualSegTrainDataset'
        },
        'ai4smallfarms_full_test_with_latent_vertex_heatmap_dualseg': {
            'data_dir': '../AI4SmallFarms',
            'factory': 'LatentVertexHeatmapDualSegTestDataset'
        },
        'ai4smallfarms_full_train_with_latent_vertex_heatmap_dualseg_jointlatent': {
            'data_dir': '../AI4SmallFarms',
            'factory': 'LatentVertexHeatmapDualSegJointLatentTrainDataset'
        },
        'ai4smallfarms_full_test_with_latent_vertex_heatmap_dualseg_jointlatent': {
            'data_dir': '../AI4SmallFarms',
            'factory': 'LatentVertexHeatmapDualSegJointLatentTestDataset'
        },

        'iflytek_full_train_with_latent_vertex_heatmap': {
            'data_dir': '../iFLYTEK',
            'factory': 'LatentVertexHeatmapTrainDataset'
        },
        'iflytek_full_test_with_latent_vertex_heatmap': {
            'data_dir': '../iFLYTEK',
            'factory': 'LatentVertexHeatmapTestDataset'
        },
        'iflytek_full_train_with_latent_vertex_heatmap_dualseg': {
            'data_dir': '../iFLYTEK',
            'factory': 'LatentVertexHeatmapDualSegTrainDataset'
        },
        'iflytek_full_test_with_latent_vertex_heatmap_dualseg': {
            'data_dir': '../iFLYTEK',
            'factory': 'LatentVertexHeatmapDualSegTestDataset'
        },
        'iflytek_full_train_with_latent_vertex_heatmap_dualseg_jointlatent': {
            'data_dir': '../iFLYTEK',
            'factory': 'LatentVertexHeatmapDualSegJointLatentTrainDataset'
        },
        'iflytek_full_test_with_latent_vertex_heatmap_dualseg_jointlatent': {
            'data_dir': '../iFLYTEK',
            'factory': 'LatentVertexHeatmapDualSegJointLatentTestDataset'
        },

    }

    @staticmethod
    def get(name):
        # data_dir = DatasetCatalog.DATA_DIR

        assert name in DatasetCatalog.DATASETS
        attrs = DatasetCatalog.DATASETS[name]

        if 'train' in name:
            split = 'train'
        elif 'val' in name:
            split = 'val'
        elif 'test' in name:
            split = 'test'
        else:
            raise ValueError(f"Cannot determine split type from dataset name: {name}")
        
        args = dict(
            data_dir=osp.join(DatasetCatalog.PROJECT_ROOT, attrs['data_dir']),
            split=split
        )

        if 'factory' in attrs:
            return dict(factory=attrs['factory'], args=args)

        if 'train' in name:
            return dict(factory="TrainDataset", args=args)
        if 'test' in name:
            if 'ann_file' in attrs:
                return dict(factory="TestDatasetWithAnnotations", args=args)
            else:
                return dict(factory="TestDataset", args=args)

        raise NotImplementedError()
