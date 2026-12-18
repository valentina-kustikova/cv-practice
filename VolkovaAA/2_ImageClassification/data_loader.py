import abc
import os


class DataLoader(abc.ABC):
    def __init__(self, data_dir):
        self.data_dir = data_dir

    @abc.abstractmethod
    def load_data(self, split):
        raise NotImplementedError("Method 'load_data' must be implemented.")


class ArchitectureDataLoader(DataLoader):
    VALID_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')

    def __init__(self, data_dir, subset='NNSUDataset'):
        super().__init__(data_dir)
        self.subset = subset

    def load_data(self, split):
        split_dir = os.path.join(self.data_dir, split)
        if not os.path.isdir(split_dir):
            if split == 'train' and os.path.isdir(os.path.join(self.data_dir, 'trainval')):
                split_dir = os.path.join(self.data_dir, 'trainval')
            elif os.path.isdir(self.data_dir):
                split_dir = self.data_dir
            else:
                raise FileNotFoundError(f"Error: directory '{split_dir}' not found.")

        if self.subset == 'all':
            search_roots = [
                os.path.join(split_dir, sub) for sub in ('NNSUDataset', 'ExtDataset')
                if os.path.isdir(os.path.join(split_dir, sub))
            ]
        else:
            subset_dir = os.path.join(split_dir, self.subset)
            search_roots = [subset_dir] if os.path.isdir(subset_dir) else [split_dir]

        class_names_set = set()
        for root in search_roots:
            for entry in os.listdir(root):
                if os.path.isdir(os.path.join(root, entry)):
                    class_names_set.add(entry)

        class_names = sorted(class_names_set)
        if not class_names:
            raise ValueError(f"Error: no class subdirectories found in '{search_roots}'.")

        image_paths = []
        labels = []
        for class_idx, class_name in enumerate(class_names):
            for root in search_roots:
                class_dir = os.path.join(root, class_name)
                if not os.path.isdir(class_dir):
                    continue
                for file_name in sorted(os.listdir(class_dir)):
                    if not file_name.lower().endswith(self.VALID_EXTENSIONS):
                        continue
                    file_path = os.path.join(class_dir, file_name)
                    if os.path.isfile(file_path):
                        image_paths.append(file_path)
                        labels.append(class_idx)

        if not image_paths:
            raise ValueError(f"Error: no images found in '{search_roots}'.")

        return image_paths, labels, class_names