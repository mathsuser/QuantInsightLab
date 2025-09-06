import os
import sys



def print_project_tree(start_path, max_depth=3, export_path=None):
    lines = []
    for root, dirs, files in os.walk(start_path):
        depth = root[len(start_path):].count(os.sep)
        if depth > max_depth:
            continue
        indent = '    ' * depth
        line = f"{indent}{os.path.basename(root)}/"
        print(line)
        lines.append(line)
        for file in files:
            file_line = f"{indent}    {file}"
            print(file_line)
            lines.append(file_line)
    if export_path:
        with open(export_path, 'w') as f:
            for line in lines:
                f.write(line + '\n')
# Dynamically find project root (2 levels up from notebook)
#project_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
#sys.path.append(project_root)
#print_project_tree(start_path=project_root, max_depth=4)
if __name__ == "__main__":
    print("Project structure:")
    project_root = os.path.abspath(os.path.join(__file__, "../.."))
    script_dir = os.path.dirname(os.path.abspath(__file__))
    export_path = os.path.join(script_dir, "project_tree.txt")
    print_project_tree(project_root, max_depth=4, export_path=export_path)
    print(f"\nProject tree exported to {export_path}")
    print("Note: This script is intended to be run from the project root directory.")