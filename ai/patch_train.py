import shutil

p = r"geochat\train\train.py"
s = open(p, encoding="utf-8").read()

old = '''    from deepspeed import zero
    from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
    if hasattr(param, "ds_id"):
'''
new = '''    if hasattr(param, "ds_id"):
        from deepspeed import zero
        from deepspeed.runtime.zero.partition_parameters import ZeroParamStatus
'''

if new in s:
    print("이미 패치돼 있습니다.")
elif old not in s:
    print("예상한 코드 형식이 아닙니다. 알려주세요.")
else:
    shutil.copy(p, p + ".bak")
    open(p, "w", encoding="utf-8").write(s.replace(old, new))
    print("패치 완료 (원본은 train.py.bak으로 백업)")