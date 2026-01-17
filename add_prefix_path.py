import os


def update_txt_paths(prefix_path, txt_dir, target_files_filter=None):
    """
    Args:
        prefix_path: Đường dẫn gốc cần thêm vào (VD: /kaggle/input/pacs/...)
        txt_dir: Thư mục chứa các file .txt (VD: /kaggle/working/.../datalists)
        target_files_filter: List các từ khóa để lọc file cần sửa.
                             Nếu None, sửa tất cả file .txt.
                             VD: ['art_painting', 'photo'] hoặc ['RealWorld']
    """
    print(f"Processing in {txt_dir} with prefix: {prefix_path}")

    count = 0
    for filename in os.listdir(txt_dir):
        if not filename.endswith(".txt"):
            continue

        # Nếu có bộ lọc, chỉ xử lý file có tên chứa từ khóa trong bộ lọc
        if target_files_filter:
            is_target = False
            for keyword in target_files_filter:
                if keyword in filename:
                    is_target = True
                    break
            if not is_target:
                continue

        file_path = os.path.join(txt_dir, filename)

        # 1. Đọc nội dung cũ
        with open(file_path, "r") as f:
            lines = f.readlines()

        # 2. Xử lý nội dung mới
        new_lines = []
        for line in lines:
            line = line.strip()
            if not line:
                continue

            # Correct parsing using rsplit to handle paths with spaces (e.g. Real World)
            parts = line.rsplit(" ", 1)

            if len(parts) < 2:
                # Handle case where line might already be malformed or empty
                new_lines.append(f"{line}\n")
                continue

            rel_path = parts[0]
            label = parts[1]

            # Check if prefix is already applied
            if not rel_path.startswith("/") and not rel_path.startswith(prefix_path):
                # Ensure no double slashes if prefix ends with /
                clean_prefix = prefix_path.rstrip("/")
                full_path = f"{clean_prefix}/{rel_path}"
                new_lines.append(f"{full_path} {label}\n")
            else:
                new_lines.append(f"{line}\n")

        # 3. Ghi đè lại file
        with open(file_path, "w") as f:
            f.writelines(new_lines)

        count += 1
        print(f"Updated: {filename}")

    print(f"Finished. Updated {count} files.\n")


def main():
    # Thư mục chứa các file txt (datalists)
    # Lưu ý: Trên Kaggle bạn cần copy thư mục datalists ra /kaggle/working trước
    txt_dir = "/kaggle/working/Domain-Generalization/data/datalists"

    # ---------------------------------------------------------
    # 1. Cấu hình cho PACS Dataset
    # Các file của PACS thường tên là: art_painting_*, cartoon_*, photo_*, sketch_*
    pacs_prefix = "/kaggle/input/pacs-dataset/pacs_data/pacs_data/"
    pacs_keywords = ["art_painting", "cartoon", "photo", "sketch"]

    # update_txt_paths(pacs_prefix, txt_dir, pacs_keywords)

    # ---------------------------------------------------------
    # 2. Cấu hình cho OfficeHome Dataset
    # Các file mình vừa tạo: Art_*, Clipart_*, Product_*, RealWorld_*
    # Kiểm tra lại đường dẫn chính xác trên Kaggle của bạn (VD: /kaggle/input/officehome/...)
    office_prefix = "/kaggle/input/officehome/"
    office_keywords = ["Art_", "Clipart_", "Product_", "RealWorld_"]

    # update_txt_paths(office_prefix, txt_dir, office_keywords)


if __name__ == "__main__":
    main()
