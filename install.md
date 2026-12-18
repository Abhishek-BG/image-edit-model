apt update && apt install -y git python3-venv tmux wget
cd ~
[ -d ComfyUI ] || git clone https://github.com/comfyanonymous/ComfyUI
cd ~/ComfyUI && git pull
[ -d venv ] || python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
