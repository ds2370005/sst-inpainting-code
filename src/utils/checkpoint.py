# 役割: 保存されたモデルの形式を検査し、互換性を確認して生成器の重みを読み込む。
"""旧簡略ネットワークと論文準拠版のモデル形式を明示的に区別する。"""
MODEL_FORMAT = 'hirahara_tables_v2'


# ── 処理に使用する関数・クラス ──────────────────
def require_model_format(checkpoint):
    if checkpoint.get('model_format') != MODEL_FORMAT:
        raise ValueError('Incompatible legacy checkpoint: revised paper architecture requires retraining (hirahara_tables_v2).')


def load_generator_state(model, checkpoint):
    require_model_format(checkpoint)
    state = checkpoint['generator_state_dict']
    # 旧2入力と新5入力、フロー尺度や時間間隔を取り違えないよう、読み込み前に検査する。
    expected_flow = hasattr(model, 'flow_signature')
    if expected_flow != ('flow_signature' in state):
        raise ValueError('RAFT有無がチェックポイントと異なります。対応する設定と学習済み重みを使用してください')
    if expected_flow:
        import torch
        if state['flow_signature'].shape != model.flow_signature.shape or not torch.equal(
                state['flow_signature'].cpu(), model.flow_signature.detach().cpu()):
            raise ValueError('RAFTの形式・反復数・移動量尺度・時間間隔がチェックポイントと異なります')
    if hasattr(model, 'anomaly_scale'):
        import torch
        if 'anomaly_scale' not in state or not torch.allclose(
            state['anomaly_scale'].cpu(), model.anomaly_scale.detach().cpu(), rtol=1e-6, atol=0):
            raise ValueError('Checkpoint anomaly normalization differs from current configuration')
    model.load_state_dict(state, strict=True)
