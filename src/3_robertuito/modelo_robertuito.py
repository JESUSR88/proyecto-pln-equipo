"""Modelo avanzado: RoBERTuito con ajuste fino (requiere GPU; pensado para Google Colab).

Piezas (Figura 5 de la metodología):
  Limpiar (preprocesamiento de tweets de pysentimiento, sobre el texto ORIGINAL) -> Partir palabras (tokenizador)
  -> Leer con contexto (cuerpo preentrenado) -> Clasificar (cabeza nueva de 4 salidas)
  -> pérdida con peso extra opcional -> Decidir (con ajuste de exigencia opcional).
"""
import numpy as np
import torch
from torch import nn
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          EarlyStoppingCallback, Trainer, TrainingArguments)

from metricas import CLASES, _f1s_desde_indices

ETIQUETA_A_ID = {c: i for i, c in enumerate(CLASES)}


def preprocesar(textos):
    """Preprocesamiento propio de RoBERTuito: usuarios -> @usuario, enlaces -> url, emojis -> texto, risas."""
    try:
        from pysentimiento.preprocessing import preprocess_tweet
        return [preprocess_tweet(t, lang="es").lower() for t in textos]
    except Exception as e:  # respaldo: nuestra limpieza (queda registrado en la salida)
        print(f"Aviso: no se pudo usar pysentimiento ({type(e).__name__}); se usa src/1_datos/limpieza.py")
        from limpieza import limpiar
        return [limpiar(t).lower() for t in textos]


class Conjunto(torch.utils.data.Dataset):
    def __init__(self, textos, etiquetas, tokenizador, max_len):
        self.enc = tokenizador(preprocesar(list(textos)), truncation=True, max_length=max_len)
        self.y = None if etiquetas is None else [ETIQUETA_A_ID[e] for e in etiquetas]

    def __len__(self):
        return len(self.enc["input_ids"])

    def __getitem__(self, i):
        item = {k: v[i] for k, v in self.enc.items()}
        if self.y is not None:
            item["labels"] = self.y[i]
        return item


class EntrenadorPonderado(Trainer):
    """Trainer cuya pérdida es la entropía cruzada con peso extra por clase (None = sin peso)."""

    def __init__(self, *args, pesos=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.pesos = None if pesos is None else torch.tensor(pesos, dtype=torch.float)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        etiquetas = inputs.pop("labels")
        salidas = model(**inputs)
        w = None if self.pesos is None else self.pesos.to(salidas.logits.device)
        perdida = nn.CrossEntropyLoss(weight=w)(salidas.logits, etiquetas)
        return (perdida, salidas) if return_outputs else perdida


def _metricas_validacion(eval_pred):
    logits = eval_pred.predictions[0] if isinstance(eval_pred.predictions, tuple) else eval_pred.predictions
    y = eval_pred.label_ids
    return {"f1_macro": float(_f1s_desde_indices(np.asarray(y), np.asarray(logits).argmax(-1)).mean())}


def _argumentos(cfg_r, carpeta, semilla, lr):
    """Construye TrainingArguments compatible con transformers 4.x y 5.x: sólo se pasan los parámetros que
    existen en la versión instalada (los nombres cambiaron entre versiones)."""
    import inspect
    validos = set(inspect.signature(TrainingArguments.__init__).parameters)
    deseados = dict(output_dir=str(carpeta), learning_rate=lr, per_device_train_batch_size=cfg_r["lote"],
                    per_device_eval_batch_size=cfg_r["lote"] * 2, num_train_epochs=cfg_r["epocas_max"],
                    weight_decay=cfg_r["weight_decay"], save_strategy="epoch", load_best_model_at_end=True,
                    metric_for_best_model="f1_macro", greater_is_better=True, save_total_limit=1, seed=semilla,
                    data_seed=semilla, fp16=torch.cuda.is_available(), report_to="none", logging_steps=50)
    deseados["eval_strategy" if "eval_strategy" in validos else "evaluation_strategy"] = "epoch"
    if "warmup_ratio" in validos:
        deseados["warmup_ratio"] = cfg_r["warmup"]
    else:   # en transformers 5, warmup_steps acepta una fracción (< 1) del entrenamiento
        deseados["warmup_steps"] = cfg_r["warmup"]
    omitidos = [k for k in deseados if k not in validos]
    if omitidos:
        print("Aviso: esta versión de transformers no acepta", omitidos, "(se omiten)")
    return TrainingArguments(**{k: v for k, v in deseados.items() if k in validos})


def softmax(logits):
    e = np.exp(logits - logits.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def entrenar_y_predecir(cfg_r, est, ev, examen, pesos, semilla, lr, carpeta):
    """Entrena con `est`, detiene con `ev` y devuelve las probabilidades de `ev` y del examen."""
    tok = AutoTokenizer.from_pretrained(cfg_r["nombre"])
    modelo = AutoModelForSequenceClassification.from_pretrained(
        cfg_r["nombre"], num_labels=len(CLASES), id2label=dict(enumerate(CLASES)), label2id=ETIQUETA_A_ID)
    d_est = Conjunto(est["comment"], est["label"], tok, cfg_r["max_len"])
    d_ev = Conjunto(ev["comment"], ev["label"], tok, cfg_r["max_len"])
    d_ex = Conjunto(examen["comment"], None, tok, cfg_r["max_len"])
    entrenador = EntrenadorPonderado(
        model=modelo, args=_argumentos(cfg_r, carpeta, semilla, lr), train_dataset=d_est, eval_dataset=d_ev,
        data_collator=DataCollatorWithPadding(tok), compute_metrics=_metricas_validacion, pesos=pesos,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=cfg_r["paciencia"])])
    entrenador.train()
    p_ev = softmax(entrenador.predict(d_ev).predictions)
    p_ex = softmax(entrenador.predict(d_ex).predictions)
    epocas = entrenador.state.epoch
    del entrenador, modelo
    torch.cuda.empty_cache()
    return p_ev, p_ex, epocas
