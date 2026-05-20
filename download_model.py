from transformers import pipeline
import os

LOCAL_MODEL_DIR = os.path.join(os.path.dirname(__file__), "models", "phowhisper")
os.makedirs(LOCAL_MODEL_DIR, exist_ok=True)

HF_MIRROR = "https://hf-mirror.com"

print(f"Downloading PhoWhisper-base model to: {LOCAL_MODEL_DIR}")
print(f"Using mirror: {HF_MIRROR}")

os.environ["HF_ENDPOINT"] = HF_MIRROR

try:
    pipe = pipeline(
        "automatic-speech-recognition",
        model="vinai/PhoWhisper-base",
        cache_dir=LOCAL_MODEL_DIR
    )
    print("Model downloaded successfully!")
except Exception as e:
    print(f"Download failed: {e}")
    print("\nTrying alternative method...")

    from huggingface_hub import snapshot_download
    try:
        snapshot_download(
            repo_id="vinai/PhoWhisper-base",
            cache_dir=LOCAL_MODEL_DIR,
            endpoint=HF_MIRROR
        )
        print("Model downloaded successfully via snapshot_download!")
    except Exception as e2:
        print(f"Alternative method also failed: {e2}")