set -ex
UV=~/.local/bin/uv
IDX="--index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match"
cd "$(dirname "$(readlink -f "$0")")"
$UV venv --python 3.10 venv
export VIRTUAL_ENV=$PWD/venv
$UV pip install --python venv/bin/python $IDX torch==2.7.1+cu128 torchaudio==2.7.1+cu128 torchvision==0.22.1+cu128
cat > constraints_local.txt <<C
torch==2.7.1+cu128
torchaudio==2.7.1+cu128
torchvision==0.22.1+cu128
numpy==1.26.4
C
grep -v -E "jupyterlab|pre-commit|onnxruntime-gpu|pesq|pystoi|tensorboard$" src/requirements.txt > req_local.txt
$UV pip install --python venv/bin/python $IDX -r req_local.txt -c constraints_local.txt
$UV pip install --python venv/bin/python $IDX -e src -c constraints_local.txt
$UV pip install --python venv/bin/python $IDX -e src/pyannote-audio -c constraints_local.txt
venv/bin/python -c "import torch, numpy, pyannote.audio, diarizen; print(torch.__version__, torch.cuda.is_available(), numpy.__version__, pyannote.audio.__version__)"
