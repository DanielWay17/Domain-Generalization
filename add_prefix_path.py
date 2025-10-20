import os


def update_txt_paths(prefix_path, txt_dir):

    for filename in os.listdir(txt_dir):
        if filename.endswith(".txt"):
            file_path = os.path.join(txt_dir, filename)

            with open(file_path, "r") as f:
                lines = f.readlines()

            with open(file_path, "w") as f:
                for line in lines:
                    line = line.strip()
                    if not line:
                        continue
                    rel_path, label = line.split()
                    new_line = f"{prefix_path}{rel_path} {label}\n"
                    f.write(new_line)

            print(f"Update successfully : {filename}")


def main():
    txt_dir = "/kaggle/working/Domain-Generalization/data/datalists"
    prefix_path = "/kaggle/input/pacs-dataset/pacs_data/pacs_data/"
    update_txt_paths(prefix_path, txt_dir)


if __name__ == "__main__":
    main()
