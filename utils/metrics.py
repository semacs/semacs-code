import torch
from torchmetrics.audio.pesq import PerceptualEvaluationSpeechQuality
from torchmetrics.audio.stoi import ShortTimeObjectiveIntelligibility
from tqdm import tqdm

def compute_metrics(eval_pred):
    sr = 16000
    recon, x = eval_pred

    if x.dim() == 3:
        x = x.squeeze(1)
    if recon.dim() == 3:
        recon = recon.squeeze(1)

    device = recon.device
    batch_size = recon.shape[0]
    
    pesq_scores = []
    stoi_scores = []
    
    with torch.no_grad():
        for i in tqdm(range(batch_size)):
            # Check if sample has sufficient energy
            if (recon[i] ** 2).mean() < 1e-6 or (x[i] ** 2).mean() < 1e-6:
                continue
            
            try:
                pesq_metric = PerceptualEvaluationSpeechQuality(sr, mode="wb").to(device)
                pesq_val = pesq_metric(recon[i:i+1], x[i:i+1])
                pesq_scores.append(pesq_val.item())
            except:
                pass
            
            try:
                stoi_metric = ShortTimeObjectiveIntelligibility(sr, extended=False).to(device)
                stoi_val = stoi_metric(recon[i:i+1], x[i:i+1])
                stoi_scores.append(stoi_val.item())
            except:
                pass
    
    results = {
        "pesq": sum(pesq_scores) / len(pesq_scores) if pesq_scores else 0.0,
        "stoi": sum(stoi_scores) / len(stoi_scores) if stoi_scores else 0.0,
    }
    return results
