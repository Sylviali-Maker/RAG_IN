import os, shutil

home = os.path.expanduser('~')

targets = [
    ('Temp', os.environ.get('TEMP', '')),
    ('pip cache', os.path.join(home, 'AppData', 'Local', 'pip', 'cache')),
    ('npm cache', os.path.join(home, 'AppData', 'Local', 'npm-cache')),
    ('modelscope temp', os.path.join(home, '.cache', 'modelscope', '._____temp')),
]

total_freed = 0
for name, path in targets:
    if not path or not os.path.exists(path):
        print(f"  {name}: 跳过")
        continue

    size = 0
    try:
        for dp, dn, fn in os.walk(path):
            for f in fn:
                fp = os.path.join(dp, f)
                try:
                    size += os.path.getsize(fp)
                    os.remove(fp)
                except:
                    pass
        # Remove empty dirs
        for dp, dn, fn in os.walk(path, topdown=False):
            try:
                os.rmdir(dp)
            except:
                pass
    except Exception as e:
        print(f"  {name}: 部分清理失败 ({e})")

    freed = size / 1024**3
    total_freed += freed
    print(f"  {name}: 清理 {freed:.2f}GB")

print(f"\n合计释放: {total_freed:.2f}GB")
