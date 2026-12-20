from pathlib import Path
from zipfile import ZipFile
from subprocess import run

folder = Path(__file__).resolve().parent / 'weights'
folder.mkdir(exist_ok=True)
rtm_zip = 'rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip'

def fetch(url, name):
    path = folder / name
    if not path.exists():
        print('Загрузка', name, flush=True)
        tmp = path.with_suffix('.part')
        run(['curl', '-fsSL', '--retry', '3', '-o', str(tmp), url], check=True)
        tmp.replace(path)
    return path

if __name__ == '__main__':
    for name in ['yolo11n-pose.pt', 'yolo11s.pt', 'yolo11m-seg.pt']:
        fetch('https://github.com/ultralytics/assets/releases/download/v8.3.0/' + name, name)
    archive = fetch('https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/' + rtm_zip, rtm_zip)
    with ZipFile(archive) as z:
        fname = next(n for n in z.namelist() if n.endswith('.onnx'))
        (folder / 'rtmpose.onnx').write_bytes(z.read(fname))
