from pylate import models

def load_colbert(path, **overrides):
    return models.ColBERT(model_name_or_path=str(path), trust_remote_code=True, **overrides)
