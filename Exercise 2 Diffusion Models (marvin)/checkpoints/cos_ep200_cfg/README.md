**Note:** this model continues training of the `cos_ep150_cfg` checkpoint with another additional 85 epochs, to a total of 200 epochs.

Drawback: The optimizer state was not saved, so AdamW started from zero again when loading the checkpoint and continuing training.