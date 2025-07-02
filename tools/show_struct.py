import os
import sys



def print_project_tree(start_path, max_depth=4):
    for root, dirs, files in os.walk(start_path):
        depth = root[len(start_path):].count(os.sep)
        if depth > max_depth:
            continue
        indent = '    ' * depth
        print(f"{indent}{os.path.basename(root)}/")
        for file in files:
            print(f"{indent}    {file}")
# Dynamically find project root (2 levels up from notebook)
project_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
sys.path.append(project_root)
#print_project_tree(start_path=project_root, max_depth=4)
if __name__ == "__main__":
# Dynamically find project root (2 levels up from notebook)
    project_root = os.path.abspath(os.path.join(os.getcwd(), ".."))
    sys.path.append(project_root)    
    print("Project structure:")
    print_project_tree(project_root, max_depth=4)
    print("\nNote: This script is intended to be run from the project root directory.")