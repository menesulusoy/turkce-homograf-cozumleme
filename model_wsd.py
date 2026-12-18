import os
os.environ.setdefault("USE_TF", "0")  # Bilgisayarda TensorFlow/Keras 3 kuruluysa transformers onu yüklemeye çalışıp çöker; proje sadece PyTorch kullanır
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
import torch
import torch.nn as nn
from transformers import BertModel, BertPreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput


class BertForTargetWSD(BertPreTrainedModel):
    """[CLS] yerine yalnızca [TGT] ... [/TGT] aralığındaki hedef kelimenin gizli vektörünü sınıflandırır."""

    def __init__(self, config):
        super().__init__(config)
        self.num_labels = config.num_labels
        self.bert = BertModel(config)
        classifier_dropout = (
            config.classifier_dropout
            if getattr(config, "classifier_dropout", None) is not None
            else config.hidden_dropout_prob
        )
        self.dropout = nn.Dropout(classifier_dropout)
        self.classifier = nn.Linear(config.hidden_size, config.num_labels)
        self.post_init()

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        token_type_ids=None,
        labels=None,
        **kwargs
    ):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        sequence_output = outputs.last_hidden_state  # (batch, seq_len, hidden)

        tgt_start_id = getattr(self.config, "tgt_start_id", None)
        tgt_end_id = getattr(self.config, "tgt_end_id", None)

        pooled_list = []
        for b in range(input_ids.size(0)):
            ids = input_ids[b]
            start_pos = (ids == tgt_start_id).nonzero(as_tuple=True)[0] if tgt_start_id is not None else []
            end_pos = (ids == tgt_end_id).nonzero(as_tuple=True)[0] if tgt_end_id is not None else []

            if len(start_pos) > 0 and len(end_pos) > 0:
                s = start_pos[0].item()
                e = end_pos[0].item()
                if e > s + 1:
                    span_vec = sequence_output[b, s + 1 : e].mean(dim=0)
                else:
                    span_vec = sequence_output[b, s]
            elif len(start_pos) > 0:
                span_vec = sequence_output[b, start_pos[0].item()]
            else:
                span_vec = sequence_output[b, 0]  # Güvenli yedek: [CLS]

            pooled_list.append(span_vec)

        pooled_output = torch.stack(pooled_list, dim=0)
        pooled_output = self.dropout(pooled_output)
        logits = self.classifier(pooled_output)

        loss = None
        if labels is not None:
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(logits.view(-1, self.num_labels), labels.view(-1))

        return SequenceClassifierOutput(
            loss=loss,
            logits=logits,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )