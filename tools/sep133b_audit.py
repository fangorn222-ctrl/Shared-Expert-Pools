"""Arithmetic companion to Shared Expert Pools v3.0, 19 December 2026.

Run with Python 3.9+ (standard library): python sep133b_audit.py
Optional: python sep133b_audit.py --coverage 0.9 --eta 0.75 --json
Parameter counts omit norms, biases, optional learned scales and external modules.
This is a sizing calculation. It neither trains a model nor predicts its quality.
"""
import argparse
import json
import math
from fractions import Fraction as F

D = 5120
V = 131072
H, KV, HD = 40, 5, 128
ND, NS, BLOCKS = 6, 48, 4
L = ND + NS
WINDOW = 4096
G = 10**9
Gi = 2**30

def model(n, r, dense, micro, expert, k, kc):
    assert D == HD * H and NS % (r*BLOCKS) == 0
    assert dense == micro + k * expert
    attn = D * (2 * H + 2 * KV) * HD
    body = L*attn + ND*3*D*dense + NS*3*D*micro
    embed = V*D
    routers = NS*512*(D+n)
    per_expert = 3*D*expert
    pool = n*per_expert
    bank = NS//r*pool
    trunk = body+embed+routers
    return dict(attention=L*attn, dense_ffn=ND*3*D*dense,
                micro_ffn=NS*3*D*micro, tied_vocab=embed, routers=routers,
                one_expert=per_expert, pool=pool, bank=bank,
                pool_count=NS//r, expert_count=NS//r*n,
                stored_trunk=trunk, D=body+embed, E=trunk+NS*k*per_expert,
                C=trunk+NS*kc*per_expert, unique=trunk+bank,
                private_full=trunk+r*bank, expert_bytes_per_gpu=bank//2,
                trunk_bytes_fp8_fp16=trunk+routers)

def cache(t):
    """One sequence. INT8 K and V, layers keep separate state."""
    return 2*KV*HD*(ND*t+NS*min(t,WINDOW))

def schedule(d,e,c):
    """Return physical trunk GPUs, expert GPUs, total. E/C denote replicas."""
    assert min(d,e,c)>=0 and e%4==0 and c%2==0
    pairs=e//4+c//2
    return [d+e+c, 2*pairs, d+e+c+2*pairs]

def compute(coverage, eta):
    if not (0 < coverage <= 1 and eta >= 0 and math.isfinite(eta)):
        raise ValueError("Expected 0 < coverage <= 1 and finite eta >= 0")
    old=model(160,2,17920,7680,2048,5,8)
    new=model(384,3,19200,8960,1280,8,16)
    assert old["bank"] == new["bank"] == 120795955200
    assert old["E"]-old["stored_trunk"] == new["E"]-new["stored_trunk"]
    assert new['unique']==new['D']+new['routers']+new['bank']
    assert schedule(2,4,0)==schedule(4,0,2)==[6,2,8]
    assert 4*12==48 and 4*4==new["pool_count"]
    # Half-up rounding of cumulative permission, always relative to original N.
    steps = [384 - int(F(384*s,40)+F(1,2)) for s in range(6)]
    vram = 80*G
    reserve = 48*Gi
    memory = dict(trunk_free_before_workspace=vram-new['trunk_bytes_fp8_fp16']-reserve,
                  expert_free_before_workspace=vram-new['expert_bytes_per_gpu'],
                  kv_arena_bytes=reserve)
    assert min(memory.values()) > 0
    memory["node_weight_payload"] = 6*new["trunk_bytes_fp8_fp16"]+new["bank"]
    memory["mixed_32x8k_16x64k_with_margin"] = (32*cache(8192)+16*cache(65536))*5//4
    memory["per_token_transfer_without_metadata"] = NS*2*D*2
    assert steps == [384,374,365,355,346,336]
    kv=[]
    for t in [4096,8192,32768,65536,131072,262144,524288,1048576]:
        raw = cache(t)
        kv.append(dict(length=t, full_MiB=2*KV*HD*L*t/2**20,
                       hybrid_MiB=raw/2**20, with_margin_MiB=1.25*raw/2**20,
                       slots_at_48_GiB_with_margin=reserve*4//(5*raw)))
    assert cache(65536)==720*2**20
    metrics = dict(coverage=coverage, eta=eta, effective_width=384*coverage*eta,
                   effective_expert_ratio=3*coverage*eta,
                   nominal_equivalent_B=(new['stored_trunk']+3*new['bank']*coverage*eta)/G,
                   eta_break_even=1/(3*coverage))
    # Per decode step per sequence in steady state. Projection and FFN MACs
    # in units of d^2. Router, head, norms and communication excluded.
    trunk_mac = ND*13.5+NS*7.5+2*(ND*65536+NS*WINDOW)/D
    expert_mac = NS/2*4*6
    assert expert_mac == NS/2*2*12
    return dict(v24=old, v30=new, illustrative_equivalence=metrics,
                relax_widths=steps, cache=kv, bytes=memory,
                mac_per_d_squared=dict(trunk_64k=trunk_mac,expert_per_gpu=expert_mac))

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--coverage",type=float,default=.90)
    ap.add_argument("--eta",type=float,default=.75)
    ap.add_argument("--json",action="store_true")
    a=ap.parse_args()
    try:
        data=compute(a.coverage,a.eta)
    except ValueError as exc:
        ap.error(str(exc))
    if a.json:
        print(json.dumps(data,indent=2,allow_nan=False))
    else:
        for name,section in data.items():
            print(name)
            if isinstance(section,dict):
                for key,val in section.items():
                    print("  ",key,val)
            else:
                for v in section:
                    print("  ",v)
