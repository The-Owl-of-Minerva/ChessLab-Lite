"""Weight-only checkpoint helpers. Local trusted PyTorch checkpoint files only."""
from pathlib import Path
import torch
from .model import PolicyValueNet

def choose_device(value):
    if value=="auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends,"mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device=torch.device(value)
    if device.type=="cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if device.type=="mps" and not (hasattr(torch.backends,"mps") and torch.backends.mps.is_available()):
        raise ValueError("MPS was requested but is unavailable")
    return device

def save_model(path,model,metadata):
    payload={"format":"chesslab-0.4","channels":model.channels,"hidden":model.hidden,
             "state_dict":{k:v.detach().cpu() for k,v in model.state_dict().items()},
             "metadata":metadata}
    path=Path(path);temp=path.with_suffix(path.suffix+".tmp")
    torch.save(payload,temp);temp.replace(path)

def load_model(path,device):
    payload=torch.load(Path(path),map_location="cpu",weights_only=True)
    from .az import FORMAT, make_model
    if payload["format"] == FORMAT:
        model = make_model(payload["config"])
        model.load_state_dict(payload["state_dict"])
        return model.to(device).eval(), payload["metadata"]
    if payload["format"]!="chesslab-0.4":
        raise ValueError("Unknown checkpoint format")
    model=PolicyValueNet(payload["channels"],payload["hidden"])
    model.load_state_dict(payload["state_dict"])
    return model.to(device).eval(),payload.get("metadata",{})

