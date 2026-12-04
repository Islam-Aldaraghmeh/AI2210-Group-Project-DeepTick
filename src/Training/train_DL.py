import argparse
import pandas as pd
import json
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from src.utils import split_siblings, timed
from src.Models.gru import GRU
from src.Models.transformer import Transformer
from src.Training.dataset_DL import build_loader

MODELS = {"gru": GRU, "transformer": Transformer}


class DLTrainer:
    def __init__(self, config):
        self.config = config
        self.loss = nn.CrossEntropyLoss()
        self.optimizer = None
        self.train_losses = []
        self.val_losses = []
        self.device = config["device"]
        
    
    def get_optimizer(self, model):
        if self.config["optimizer_name"] == "AdamW":
            return optim.AdamW(
                model.parameters(),
                lr = self.config["learning_rate"]
                )
        else:
            raise ValueError(f"Unknown optimizer: {self.config['optimizer_name']}")
    
        
    def train_epoch(self, model, optimizer, train_loader, val_loader):
        model.train()
        train_loss = 0
        val_loss = 0
        for x, y in train_loader:
            x, y = x.to(self.device), y.to(self.device)
            optimizer.zero_grad()
            pred = model(x)
            loss = self.loss(pred, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        epoch_train_loss = train_loss / len(train_loader)
        
        model.eval()
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(self.device), y.to(self.device)
                pred = model(x)
                loss = self.loss(pred, y)
                val_loss += loss.item()
        
        epoch_val_loss = val_loss / len(val_loader)
        
        out = {
            "epoch_train_loss": epoch_train_loss,
            "epoch_val_loss": epoch_val_loss,
            }
        
        return out
    
    
    def train(self, model, train_loader, val_loader, fresh = False):
        model.to(self.device)
    
        if self.optimizer is None or fresh:
            self.optimizer = self.get_optimizer(model)
            self.train_losses = []
            self.val_losses = []
        
        start = len(self.train_losses) + 1
        last = start + self.config["num_epochs"] - 1
        for epoch in range(start, last + 1):
            result = self.train_epoch(model, self.optimizer, train_loader, val_loader)
            epoch_train_loss = result["epoch_train_loss"]
            epoch_val_loss = result["epoch_val_loss"]
            
            self.train_losses.append(epoch_train_loss)
            self.val_losses.append(epoch_val_loss)

            print(f"Epoch {epoch}/{last}: train: {epoch_train_loss:.4f} | val: {epoch_val_loss:.4f}")


@timed
def train_DL(train, val, artifacts, config):
    """trains one deep model and logs its train and val loss per epoch"""
    
    # Read config
    seed = config["seed"]
    settings = config["model"]
    
    # fixes the starting weights and the order of the batches
    torch.manual_seed(seed)
    
    n_classes = len(artifacts["classes"])
    model = MODELS[settings["name"]](settings, artifacts["feature_columns"], n_classes)
    
    train_loader = build_loader(train, model.cols, config, shuffle=True)
    val_loader = build_loader(val, model.cols, config, shuffle=False)
    
    trainer = DLTrainer(config)
    trainer.train(model, train_loader, val_loader)
    
    training_log = pd.DataFrame({
        "epoch": range(1, len(trainer.train_losses) + 1),
        "train_log_loss": trainer.train_losses,
        "val_log_loss": trainer.val_losses,
        })
    
    out = {
        # predict runs on cpu
        "model": model.cpu(),
        "training_log": training_log,
        }
    
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_path", required=True)
    parser.add_argument("--artifacts_dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    
    artifacts_dir = Path(args.artifacts_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(args.config, "r") as f:
        config = json.load(f)
    
    paths, _ = split_siblings(args.train_path)
    train = pd.read_csv(paths["train"])
    val = pd.read_csv(paths["val"])
    artifacts = {name: pd.read_csv(artifacts_dir / f"{name}.csv") for name in ["classes", "feature_columns"]}
    
    out = train_DL(train, val, artifacts, config)
    
    name = config["model"]["name"]
    # the full model is saved, not a state_dict, so evaluate.py can load it
    torch.save(out["model"], output_dir / f"{name}.pt")
    out["training_log"].to_csv(output_dir / f"{name}_training_log.csv", index=False)
