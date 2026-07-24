from evolvegcn import EvolveGCNH, EvolveGCNO
from gcn_lstm import GCNLSTM
from dysat import DySAT
from htgn import HTGN
from roland import ROLAND
from base import InnerProductDecoder

MODEL_REGISTRY = {
    "EvolveGCN-H": EvolveGCNH,
    "GCN-LSTM": GCNLSTM,
    "DySAT": DySAT,
    "ROLAND": ROLAND,
    "EvolveGCN-O": EvolveGCNO,
    "HTGN": HTGN,

}