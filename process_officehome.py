import os
import random
from collections import defaultdict


def process_imagelist(input_file, output_dir, split_ratio=0.8):
    # 1. Define mappings: "Folder Name on Disk" -> "Domain Key in Code"
    # This maps the actual folder name (e.g. "Real World") to the standard key (e.g. "RealWorld")
    domain_map = {
        "Real World": "RealWorld",
        "Art": "Art",
        "Clipart": "Clipart",
        "Product": "Product",
    }

    # 2. Read and parse the raw file
    print(f"Reading {input_file}...")
    with open(input_file, "r") as f:
        lines = f.readlines()

    # Container to hold data: data_by_domain[domain_key] = [(relative_path, class_name), ...]
    data_by_domain = defaultdict(list)
    all_classes = set()

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Take first column: D:/Dataset.../Art/Alarm_Clock/001.jpg
        raw_path = line.split("|")[0].strip().replace("\\", "/")

        parts = raw_path.split("/")
        if len(parts) < 3:
            continue

        # Extract info (Adjust indices if needed based on input file structure)
        # Structure: .../[Domain]/[Category]/[Filename]
        filename = parts[-1]
        class_name = parts[-2]
        raw_domain_folder = parts[-3]  # e.g. "Real World"

        # Determine the Domain KEY (for filename, e.g. RealWorld)
        # If not in map, fallback to raw name
        domain_key = domain_map.get(raw_domain_folder, raw_domain_folder)

        # Build clean relative path using the ACTUAL FOLDER NAME (for content path)
        # e.g. "Real World/Alarm_Clock/001.jpg"
        rel_path = f"{raw_domain_folder}/{class_name}/{filename}"

        data_by_domain[domain_key].append((rel_path, class_name))
        all_classes.add(class_name)

    # 3. Create Global Class Mapping (Alphabetical Order)
    sorted_classes = sorted(list(all_classes))
    class_to_idx = {cls: idx for idx, cls in enumerate(sorted_classes)}
    print(f"Found {len(sorted_classes)} unique classes.")

    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # 4. Write output files per domain
    for domain_key, entries in data_by_domain.items():
        # Shuffle for randomness before split
        random.shuffle(entries)

        # Split Train/Test
        split_idx = int(len(entries) * split_ratio)
        train_data = entries[:split_idx]
        test_data = entries[split_idx:]

        # Function to write a list to file
        def write_list(filename, data):
            full_path = os.path.join(output_dir, filename)
            with open(full_path, "w") as f:
                for rel_path, cls_name in data:
                    label = class_to_idx[cls_name]
                    f.write(f"{rel_path} {label}\n")
            print(f"Created {filename}: {len(data)} images")

        # Filenames use the cleaned key (e.g. RealWorld_train.txt)
        write_list(f"{domain_key}_train.txt", train_data)
        write_list(f"{domain_key}_test.txt", test_data)
        write_list(f"{domain_key}_val.txt", test_data)

    print("Processing complete.")


if __name__ == "__main__":
    # Settings
    INPUT_FILE = "data/officehome/imagelist.txt"
    OUTPUT_DIR = "data/datalists"
    TRAIN_RATIO = 0.8  # 80% Train, 20% Test

    process_imagelist(INPUT_FILE, OUTPUT_DIR, TRAIN_RATIO)
