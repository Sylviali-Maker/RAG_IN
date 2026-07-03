import os

def dir_size(path):
    total = 0
    try:
        for dp, dn, fn in os.walk(path):
            for f in fn:
                try:
                    total += os.path.getsize(os.path.join(dp, f))
                except:
                    pass
    except:
        pass
    return total

home = os.path.expanduser('~')
targets = {
    'Temp': os.environ.get('TEMP', ''),
    'pip cache': os.path.join(home, 'AppData', 'Local', 'pip', 'cache'),
    'conda pkgs': os.path.join(home, '.conda', 'pkgs'),
    'npm cache': os.path.join(home, 'AppData', 'Local', 'npm-cache'),
    'modelscope': os.path.join(home, '.cache', 'modelscope'),
    'huggingface': os.path.join(home, '.cache', 'huggingface'),
    'Windows Temp': r'C:\Windows\Temp',
}

print("=== C盘缓存清理检查 ===\n")
total_all = 0
for name, path in targets.items():
    if path and os.path.exists(path):
        size = dir_size(path)
        total_all += size
        print(f"  {name}: {size/1024**3:.2f}GB")
    else:
        print(f"  {name}: 不存在或无权限")

print(f"\n  合计: {total_all/1024**3:.2f}GB")

# 检查 modelscope 缓存下有什么
ms_path = os.path.join(home, '.cache', 'modelscope')
if os.path.exists(ms_path):
    print(f"\nmodelscope 缓存内容:")
    for item in os.listdir(ms_path):
        item_path = os.path.join(ms_path, item)
        if os.path.isdir(item_path):
            s = dir_size(item_path)
            print(f"  {item}: {s/1024**3:.2f}GB")
        else:
            s = os.path.getsize(item_path)
            print(f"  {item}: {s/1024**2:.1f}MB")

# 检查 huggingface 缓存
hf_path = os.path.join(home, '.cache', 'huggingface')
if os.path.exists(hf_path):
    print(f"\nhuggingface 缓存内容:")
    for item in os.listdir(hf_path):
        item_path = os.path.join(hf_path, item)
        if os.path.isdir(item_path):
            s = dir_size(item_path)
            print(f"  {item}: {s/1024**3:.2f}GB")
