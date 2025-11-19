import torch, sys, os

src = sys.argv[1] if len(sys.argv) > 1 else "./checkpoints/best.pt"
dst = sys.argv[2] if len(sys.argv) > 2 else "./checkpoints/best_app.pt"

state = torch.load(src, map_location="cpu")
if isinstance(state, dict) and "state_dict" in state:
    state = state["state_dict"]

# Zamiana prefiksu 'model.' -> 'base.'
remapped = {}
for k, v in state.items():
    if isinstance(k, str) and k.startswith("model."):
        remapped[k.replace("model.", "base.", 1)] = v
    else:
        remapped[k] = v

torch.save(remapped, dst)
print("Zapisano:", os.path.abspath(dst))