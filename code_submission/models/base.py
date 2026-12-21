import pytorch_lightning as pl


class BaseLightningModel(pl.LightningModule):
    def __init__(self, num_classes, lr=1e-4, weight_decay=1e-5):
        super().__init__()
        self.save_hyperparameters()
        self.num_classes = num_classes
        self.lr = lr
        self.weight_decay = weight_decay

    def forward(self, batch):
        raise NotImplementedError("Must be implemented in subclass")
