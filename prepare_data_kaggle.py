import os
import random


def prepare_data_kaggle(root_dir, output_dir, split_ratio=0.8):
    """
    Quét trực tiếp cấu trúc thư mục trên Kaggle để tạo datalist.
    root_dir: Thư mục gốc chứa các domain (VD: /kaggle/input/officehome/.../OfficeHomeDataset_10072016)
    """
    print(f"Scanning data from: {root_dir}")

    # 1. Detect Domains
    domains = [
        d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))
    ]
    print(f"Found domains: {domains}")

    # Mapping tên domain chuẩn cho code (bỏ dấu cách)
    domain_map = {
        "Real World": "RealWorld",
        "Art": "Art",
        "Clipart": "Clipart",
        "Product": "Product",
    }

    # 2. Collect all images and classes
    data_by_domain = {}
    all_classes = set()

    for dom in domains:
        print(f"Processing domain: {dom}...")
        dom_path = os.path.join(root_dir, dom)
        clean_dom_name = domain_map.get(dom, dom)  # e.g. "Real World" -> "RealWorld"

        images = []
        classes = [
            c for c in os.listdir(dom_path) if os.path.isdir(os.path.join(dom_path, c))
        ]

        for cls in classes:
            all_classes.add(cls)
            cls_path = os.path.join(dom_path, cls)
            for img_name in os.listdir(cls_path):
                if img_name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
                    full_path = os.path.join(cls_path, img_name)
                    images.append((full_path, cls))

        data_by_domain[clean_dom_name] = images

    # 3. Create Class Mapping
    sorted_classes = sorted(list(all_classes))
    class_to_idx = {cls: idx for idx, cls in enumerate(sorted_classes)}
    print(f"Total unique classes: {len(sorted_classes)}")

    # 4. Write output files
    os.makedirs(output_dir, exist_ok=True)

    for dom_key, entries in data_by_domain.items():
        random.shuffle(entries)
        split_idx = int(len(entries) * split_ratio)

        train_data = entries[:split_idx]
        test_data = entries[split_idx:]

        def write_file(fname, data):
            fpath = os.path.join(output_dir, fname)
            with open(fpath, "w") as f:
                for path, cls_name in data:
                    label = class_to_idx[cls_name]
                    f.write(f"{path} {label}\n")
            print(f"Saved {fname}: {len(data)} images")

        write_file(f"{dom_key}_train.txt", train_data)
        write_file(f"{dom_key}_test.txt", test_data)
        write_file(f"{dom_key}_val.txt", test_data)


if __name__ == "__main__":
    INPUT_ROOT = "/kaggle/input/officehome/datasets/OfficeHomeDataset_10072016"
    OUTPUT_DIR = "/kaggle/working/Domain-Generalization/data/datalists"

    prepare_data_kaggle(INPUT_ROOT, OUTPUT_DIR)
