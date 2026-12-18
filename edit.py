import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation
import gc, math, uuid, random, datetime, torch
from PIL import Image
from diffusers import QwenImage21Pipeline

# =================== Settings ===================
STEPS = 40                 # official recommendation for Qwen-Image-2.1
LOW_VRAM = "auto"          # "auto" = decide from GPU size | True = CPU offload | False = all on GPU
IMAGE_MODEL = "Qwen/Qwen-Image-2.1"

# Official Qwen-Image-2.1 native sizes (output is matched to the input's aspect ratio)
SIZES = [(2048, 2048), (2400, 1792), (1792, 2400), (2528, 1696),
         (1696, 2528), (2752, 1536), (1536, 2752)]

# =================== Folders ===================
BASE = os.path.dirname(os.path.abspath(__file__))
IN_DIR = next((os.path.join(BASE, d) for d in ("image", "images") if os.path.isdir(os.path.join(BASE, d))),
              os.path.join(BASE, "images"))
OUT_DIR = os.path.join(BASE, "output")
os.makedirs(IN_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
EXTS = (".png", ".jpg", ".jpeg", ".webp", ".bmp")

def list_images():
    return sorted(f for f in os.listdir(IN_DIR) if f.lower().endswith(EXTS))

# =================== Image helpers ===================
def load_rgba(path):
    img = Image.open(path); img.load()
    return img.convert("RGBA")

def best_size(img, scale):
    r = math.log(img.width / img.height)
    w, h = min(SIZES, key=lambda s: abs(math.log(s[0] / s[1]) - r))
    return int(w * scale) // 32 * 32, int(h * scale) // 32 * 32

# =================== Terminal UI ===================
try:
    import questionary
    HAS_Q = True
except ImportError:
    HAS_Q = False

def select(msg, choices):
    if HAS_Q:
        return questionary.select(msg, choices=choices).ask()
    print(f"\n{msg}")
    for i, c in enumerate(choices, 1):
        print(f"  {i}. {c}")
    raw = input("Pick a number: ").strip()
    return choices[int(raw) - 1] if raw.isdigit() and 0 < int(raw) <= len(choices) else None

def ask_prompt():
    if HAS_Q:
        return (questionary.text("Prompt:").ask() or "").strip()
    return input("Prompt: ").strip()

def pick_image():
    files = list_images()
    if not files:
        print(f"\nNo images found in {IN_DIR} — add some and run again.")
        return ""
    choice = select(f"Select input image ({IN_DIR}):", files + ["[ Quit ]"])
    return "" if choice in (None, "[ Quit ]") else os.path.join(IN_DIR, choice)

def pick_refs(exclude):
    files = [f for f in list_images() if os.path.join(IN_DIR, f) != exclude]
    if not files:
        return []
    if HAS_Q:
        picks = questionary.checkbox("Reference images (space = select, enter = confirm/skip):", choices=files).ask() or []
    else:
        for i, f in enumerate(files, 1):
            print(f"  {i}. {f}")
        raw = input("Reference numbers, comma-separated (blank for none): ").strip()
        picks = [files[int(n) - 1] for n in raw.split(",") if n.strip().isdigit() and 0 < int(n) <= len(files)]
    return [os.path.join(IN_DIR, f) for f in picks][:9]   # model max = 10 images total

def random_name():
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(OUT_DIR, f"edit_{ts}_{uuid.uuid4().hex[:6]}.png")

# =================== Load model ===================
scale = 1 if (select("Output quality:", ["2K (best, native)", "1K (faster, less VRAM)"]) or "").startswith("2K") else 0.5

vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
if LOW_VRAM == "auto":
    LOW_VRAM = vram_gb < 60   # weights ~40 GB + 2K decode needs headroom, so 48 GB cards offload
print(f"GPU: {torch.cuda.get_device_name(0)} ({vram_gb:.0f} GB) -> {'CPU offload' if LOW_VRAM else 'all on GPU'}")

print("Loading model...")
pipe = QwenImage21Pipeline.from_pretrained(IMAGE_MODEL, torch_dtype=torch.bfloat16)
if LOW_VRAM:
    pipe.enable_model_cpu_offload()
else:
    pipe.to("cuda")
# Decode the image in tiles/slices to cut peak memory (if this VAE supports it)
for fn in ("enable_tiling", "enable_slicing"):
    if hasattr(pipe.vae, fn):
        try:
            getattr(pipe.vae, fn)()
        except Exception:
            pass
print("Model ready.")

def free_gpu():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()

# =================== Generate ===================
def generate(inp, refs, prompt):
    global scale
    main = load_rgba(inp)
    images = [main] + [load_rgba(r) for r in refs]
    while True:
        w, h = best_size(main, scale)
        seed = random.randint(0, 2**31 - 1)
        print(f"\nGenerating {w}x{h} | input: {os.path.basename(inp)} | refs: {len(refs)} | seed: {seed}")
        free_gpu()
        try:
            with torch.inference_mode():
                result = pipe(
                    prompt=prompt,
                    image=images if refs else main,
                    width=w, height=h,
                    num_inference_steps=STEPS,
                    generator=torch.Generator("cuda").manual_seed(seed),
                ).images[0]
            break
        except torch.OutOfMemoryError:
            free_gpu()
            if scale <= 0.5:
                print("Out of GPU memory even at 1K. Try fewer reference images.")
                return
            print("Out of GPU memory at 2K — switching to 1K for the rest of this session.")
            scale = 0.5
        finally:
            free_gpu()
    out = random_name()
    result.save(out)
    with open(out[:-4] + ".txt", "w", encoding="utf-8") as f:   # prompt + seed next to the image
        f.write(f"seed: {seed}\nsize: {w}x{h}\nprompt: {prompt}\n")
    print("saved", out)

# =================== Interactive loop ===================
nxt = None
while True:
    inp = pick_image()
    if not inp:
        break
    refs = pick_refs(exclude=inp)
    if refs:
        print("Image order: " + ", ".join(f"image {i} = {os.path.basename(p)}" for i, p in enumerate([inp] + refs, 1)))
    prompt = ask_prompt()
    if not prompt:
        print("No prompt given, skipping.")
        continue

    while True:
        generate(inp, refs, prompt)
        nxt = select("Next:", ["Try again (new seed)", "Same image, new prompt", "New image", "Quit"])
        if nxt == "Try again (new seed)":
            continue
        if nxt == "Same image, new prompt":
            prompt = ask_prompt() or prompt
            continue
        break
    if nxt in (None, "Quit"):
        break

print("Bye.")
