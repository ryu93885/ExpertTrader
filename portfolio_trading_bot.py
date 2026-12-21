import MetaTrader5 as mt5
import pandas as pd
import numpy as np
import torch
import joblib
import time
from datetime import datetime,timedelta
import os
import sys
import logging
import io
import csv
import gc
import json
import traceback
from collections import deque

# 💡 追加: プロセスのメモリ使用量を診断ログに残すための任意依存。
# 未インストールでも起動を止めないよう、失敗時はNoneのままにする。
try:
    import psutil
except ImportError:
    psutil = None
import matplotlib.pyplot as plt
import mplfinance as mpf
import gymnasium as gym

from torchvision import transforms
from PIL import Image
from gymnasium import spaces
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

# カスタムモジュールのパス設定
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from datafetch_modeltrain.model import MultimodalFXmodel, SYMBOL_TO_ID
from datafetch_modeltrain.rl_checkpoint_utils import log_model_summary
from trade.live_datafetch import get_live_features

# ディレクトリ設定
SAVE_MODEL_DIR = "../datafetch_modeltrain/saved_model"       
RL_MODEL_DIR = "../datafetch_modeltrain/saved_rl_models" 
SCALER_DIR = "../datafetch_modeltrain/saved_models"
LOG_DIR = "trading_logs"
os.makedirs(LOG_DIR, exist_ok=True)

# 資金管理・インターバル設定
INTERVAL_CONFIG = {"short": 5 * 60, "medium": 15 * 60, "long": 4 * 60 * 60}
MAGIC_NUMBER = 20260626
MIN_RR_RATIO = 1.5  # portfolio_env.py の学習時ロジックと一致させる最低リスクリワード比
# 💡 サーキットブレーカー: self.recent_losses[sym](銘柄別の直近連敗数、0.9倍/サイクルで減衰)が
# この値以上になったら、その銘柄への新規エントリーを一時停止する。3.0は概ね「短期間に3〜4回
# 連敗した状態」に相当し、実際のテストトレードで見られたGBPJPY等の高速な同方向再エントリー連敗
# (最夢22連敗)を早期に遅断することを狙っている。値が下がれば(勝ちの有無に関わらず時間経過で
# 自然減衰する)自動的に再開する。
CIRCUIT_BREAKER_THRESHOLD = 3.0

MAX_LOT_SIZE = 5.0  # portfolio_env.py の学習時ロジックと一致させるロット数の絶対上限

# 💡 追加(2026-11-24の検証への対応): 2026-11-24、balance100万円に対してGOLD 1.8ロット
# (想定の数十倍規模)のエントリーが発生した。主要因・安全弁(_send_orderの
# absolute_safety_cap)のどちらも symbol_info.trade_tick_value/trade_tick_size を
# 使った同じ計算式に依存しているため、この値がATRの異常値(データ不足・瞬間的な
# 異常値等)やブローカー側のシンボル仕様の取得不良で誤っていた場合、安全弁も
# 同時に無効化されてしまう構造的弱点があった。
# そのため、ATR/SL距離/tick_value を一切使わない、独立した計算経路での
# 最終防衛ラインを追加する。mt5.order_calc_margin()(ブローカー側の証拠金計算
# エンジン。tick_value/tick_sizeとは別のMT5サブシステムで、通貨換算も内部で
# 正しく行われる)で実際に必要な証拠金を取得し、資産(equity)に対する比率で
# 直接上限をかける。ATR計算・tick_value取得のどちらが誤っていても、この
# チェックは独立して機能する。0.3(30%)は、通常のリスクベースのロット計算では
# まず到達しないはずの、あくまで異常値用の最終防衛ライン。
MAX_MARGIN_TO_EQUITY_RATIO = 0.3

# 💡 追加(2026-11-28の要望への対応): 2026-11-23のGOLD 1.8ロット事故では、balanceが
# 一時的に負値になるまで資産が落ち込んだ(通常は想定していない事態)。個別の原因
# (ロットサイズ・観測値の計算等)を一つずつ塞ぐアプローチに加えて、原因を問わず
# 資産そのものが壊滅的に減少した場合に無条件でプロセスを強制終了する最終防衛ラインを
# 設ける。基準値はボット起動(プロセス再起動)時点のbalance(self.initial_balance。
# _build_sac_observationの観測特徴量と同じ値を共有する)とし、以後に取得した
# balanceがその40%を下回った時点で強制終了する(sys.exit()はExceptionではなく
# BaseExceptionのため、run_trading_loop/main()のexcept Exceptionによる自動再起動
# ロジックには捕まらず、確実にプロセスが終了する)。
EMERGENCY_STOP_BALANCE_RATIO = 0.4

# 💡 追加(2026-11-25の要望への対応): ブローカーを乗り換えると、同じ銘柄でも表記が
# 異なる場合がある(例: GOLD→XAUUSD、USDJPY→USDJPYz等、"z"はゼロ口座用の別シンボル)。
# TARGET_SYMBOLS(学習・モデル側の固定名=カノニカル名)はそのままに、実際にMT5へ
# 送る銘柄名だけを自動解決する(resolve_broker_symbols参照)。
#
# GOLDのように、カノニカル名とブローカー側表記がまったく違う(前方一致で見つからない)
# 場合だけここにエイリアスを追加する。USDJPY等は辞書に無くてもカノニカル名自体を
# 接頭辞として自動的に使う(resolve_broker_symbols参照)ため、ここに列挙する必要はない。
SYMBOL_ALIASES = {
    "GOLD": ["XAUUSD", "GOLD"],
}

# 💡 自動検索が誤った銘柄を選んでしまう場合の手動上書き用(通常は空のままでよい)。
# 例: SYMBOL_OVERRIDE_MAP = {"GOLD": "XAUUSD.raw"}
SYMBOL_OVERRIDE_MAP = {}


def resolve_broker_symbols(canonical_symbols):
    """
    接続中のMT5サーバーの実際の銘柄一覧(mt5.symbols_get())から、カノニカル名
    (TARGET_SYMBOLS。学習・モデル側で使う固定の名前)に対応する実際のブローカー側
    銘柄名を自動検索する。戻り値は {カノニカル名: ブローカー側名} の辞書。

    検索順位:
      1. SYMBOL_OVERRIDE_MAP(手動指定。最優先)
      2. 完全一致(カノニカル名がそのまま存在する)
      3. エイリアス・前方一致(SYMBOL_ALIASESに無ければカノニカル名自体を接頭辞として使う)。
         複数候補がある場合、"z"(ゼロ口座)で終わるものは優先度を下げ(要望通り標準口座を
         優先)、残りの中から最も短い(カノニカル名に近い)ものを選ぶ。

    1つでも解決できない銘柄があれば例外を送出する(気づかないまま稼働するのを防ぐため)。
    """
    all_symbols = mt5.symbols_get()
    if not all_symbols:
        raise RuntimeError("MT5から銘柄一覧を取得できませんでした(symbols_get()が空です)。")
    available_names = {s.name for s in all_symbols}

    resolved = {}
    unresolved = []
    for canonical in canonical_symbols:
        override = SYMBOL_OVERRIDE_MAP.get(canonical)
        if override:
            if override in available_names:
                resolved[canonical] = override
                logger.info(f"🔧 [{canonical}] SYMBOL_OVERRIDE_MAPの指定を使用します: {override}")
                continue
            logger.warning(
                f"⚠️ [{canonical}] SYMBOL_OVERRIDE_MAPで指定された{override}がブローカーに"
                "見つかりません。自動検索にフォールバックします。"
            )

        if canonical in available_names:
            resolved[canonical] = canonical
            continue

        aliases = SYMBOL_ALIASES.get(canonical, [canonical])
        candidates = [
            name for name in available_names
            if any(name.upper().startswith(alias.upper()) for alias in aliases)
        ]
        if not candidates:
            unresolved.append(canonical)
            continue

        candidates.sort(key=lambda n: (n.upper().endswith("Z"), len(n)))
        resolved[canonical] = candidates[0]
        extra = f"(他の候補: {candidates[1:]})" if len(candidates) > 1 else ""
        logger.info(f"🔍 [{canonical}] ブローカー側の銘柄名を自動解決しました: {candidates[0]} {extra}")

    if unresolved:
        raise RuntimeError(
            f"以下の銘柄に対応するシンボルがブローカー側に見つかりませんでした: {unresolved} "
            "(SYMBOL_ALIASES/SYMBOL_OVERRIDE_MAPへの追加が必要な可能性があります)"
        )
    return resolved


# 💡 修正(2026-11-06): sweep_entry_threshold.py / test_portfolio.py による検証の結果、
# window=500, percentile=50, max_concurrent_positions=5, risk_per_trade_pct=7% が
# これまで検証した中で最も再現性の高い(期間を分割しても一貫してプラスを維持する)
# 設定として採用された。portfolio_env.py の同名定数と一致させる。
#
# 💡 修正(2026-12-20の要望への対応): 2026-11-28〜12-17のテスト運用で、適切な
# 証拠金管理により銘柄数そのものによるリスクは顕在化しなかった。この実績を踏まえ、
# 対象7銘柄すべてに1ポジションずつ持つ権利を確保する(実質的な上限撤廃)方針に
# 変更する。銘柄内の重複保有は、position_before != 0.0 の場合に existing_position
# として新規判断自体をスキップする既存ロジックで引き続き防止される。
#
# ⚠️ 既知のリスク: 現在のRLモデル(2.5Mステップ)は portfolio_env.py 側の
# MAX_CONCURRENT_POSITIONS=5 の環境で学習・検証されたものであり、6〜7銘柄同時
# 保有という状況を学習時に一度も経験していない。ライブ側だけ先行して7に緩める
# ため、この未経験領域での挙動は実績による裏付けが無い状態でのテストとなる。
MAX_CONCURRENT_POSITIONS = 7

# 💡 追加(2026-11-06): 固定閾値0.2から、portfolio_env.py の動的エントリー閾値
# (銘柄ごとの直近のabs(act_direction)分布に基づくパーセンタイル)に変更する。
# window=500: 銘柄ごとに直近500回分(約500サイクル=medium modeで約5.2日分)の
# 行動の強さを保持する。percentile=50: その50パーセンタイル値を閾値とする。
# サンプルがwindow分溢まるまではENTRY_THRESHOLD_FALLBACK(従来の固定値0.2)を使う
# (起動直後・再起動直後は従来通りの振る舞いになる)。
ENTRY_THRESHOLD_WINDOW = 500
ENTRY_THRESHOLD_PERCENTILE = 50
ENTRY_THRESHOLD_FALLBACK = 0.2
ENTRY_THRESHOLD_FLOOR = 0.05

# 💡 追加(2026-11-06): portfolio_env.py の RISK_PER_TRADE_PCT_DEFAULT と同じ役割。
# 検証の結果、2%から7%に変更する(sweep_entry_threshold.py / test_portfolio.py の
# --risk-per-trade-pct による検証を参照)。
RISK_PER_TRADE_PCT = 0.07

# 💡 追加: モデルの見直し(再学習判断・報酬設計の検証)に使うための診断ログ。
# 自由記述のlogging.info()だけでは後から集計しづらいため、判断根拠(分析モデルの
# 生出力・モデルのアクション・スキップ理由)と約定結果を、それぞれCSVに構造化して残す。
DECISION_LOG_HEADERS = [
    "timestamp", "symbol", "prob_0", "prob_1", "prob_2", "risk_val",
    "position_before", "unrealized_pnl_ratio", "recent_losses",
    "act_direction", "act_tp", "act_sl",
    "decision", "lot_size", "sl_dist", "tp_dist", "order_retcode",
    "equity", "balance",
    # 💡 追加(2026-11-24の検証への対応): GOLDで想定外に大きいロットが送られた事故の
    # 原因調査用。ロット計算の中間値をすべて残し、再発時に即座に原因を特定できるようにする。
    "atr", "risk_amount", "trade_tick_value", "trade_tick_size", "raw_lot_before_cap",
]
TRADE_LOG_HEADERS = ["timestamp", "symbol", "profit", "volume", "price", "outcome"]

# 💡 追加(2026-11-25の要望への対応): ブローカーを乗り換えても過去のテスト結果
# (decision_log_*.csv / trade_log_*.csv / bot_*.log)は削除せず蓄積し続ける運用の
# ため、どの行からブローカー・セッションが変わったのかを後から判別できる記録が
# 必要。decision_log/trade_logの既存スキーマ(列構成)を変えると、既にある古い
# ファイルの列数と食い違って壊れてしまうため、独立した専用のCSVに分離する。
# 起動のたびに(ブローカーを変えたかどうかに関わらず)1行だけ追記する。
SESSION_LOG_HEADERS = ["timestamp", "broker_company", "broker_server", "login", "mode", "resolved_symbols"]

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

class DummyEnvForLoading(gym.Env):
    """💡 SB3のチェックをパスするためのポートフォリオ用ダミー環境"""
    def __init__(self, observation_shape, num_actions):
        super(DummyEnvForLoading, self).__init__()
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=observation_shape, dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(num_actions,), dtype=np.float32)
        
    def reset(self, seed=None, options=None): 
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}
        
    def step(self, action): 
        return np.zeros(self.observation_space.shape, dtype=np.float32), 0.0, False, False, {}

class PortfolioFXTradingBot:
    def __init__(self, symbols, mode, broker_symbols=None):
        self.symbols = symbols
        self.num_symbols = len(symbols)
        self.mode = mode
        # 💡 追加(2026-11-25): {カノニカル名: ブローカー側の実際の銘柄名}。
        # self.symbols(カノニカル名)はモデル・ログ・SYMBOL_TO_ID等の唯一の
        # 識別子として従来通り使い、MT5へのAPI呼び出しだけこちらに変換する
        # (resolve_broker_symbols参照)。未指定時はカノニカル名をそのまま使う
        # (ブローカー側の表記が完全一致する場合の後方互換)。
        self.broker_symbol = broker_symbols or {sym: sym for sym in symbols}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 観測・行動空間の次元
        # 💡 portfolio_env.py ver209.0 と合わせ、銘柄別の直近連敗数(1) を追加
        self.obs_shape = ((4 + 2 + 1) * self.num_symbols + 1,)
        self.num_actions = self.num_symbols * 3

        self.initial_balance = None
        self.vec_normalize = None

        # 💡 portfolio_env.py の self.recent_losses (銘柄別・直近連敗数) と同じ役割。
        # ライブでは学習時のようにその場でSL/TP判定できないため、
        # 「前回チェック時にあったポジションが今回無くなっている」ことを検知し、
        # MT5の約定履歴から損失決済だったかを確認して更新する(_update_recent_losses参照)。
        self.recent_losses = {sym: 0.0 for sym in self.symbols}
        self._last_known_position = {sym: 0.0 for sym in self.symbols}

        # 💡 追加(2026-11-06): portfolio_env.py の self.recent_abs_act_direction と
        # 同じ役割。動的エントリー閾値の計算に使う、銘柄ごとの直近abs(act_direction)履歴。
        # ボット再起動時はリセットされる(recent_losses等、既存の状態と同じ扱い)ため、
        # 再起動直後はENTRY_THRESHOLD_WINDOW分(約5日)溢まるまでENTRY_THRESHOLD_FALLBACKで動く。
        self.recent_abs_act_direction = {
            sym: deque(maxlen=ENTRY_THRESHOLD_WINDOW) for sym in self.symbols
        }

        # 💡 追加: モデル見直し用の診断ログ(判断ログ・約定結果ログ)の保存先
        self.decision_log_path = os.path.join(LOG_DIR, f"decision_log_{mode}.csv")
        self.trade_log_path = os.path.join(LOG_DIR, f"trade_log_{mode}.csv")
        self._init_csv_log(self.decision_log_path, DECISION_LOG_HEADERS)
        self._init_csv_log(self.trade_log_path, TRADE_LOG_HEADERS)

        # スケーラーのロード
        self.scalers = {}
        scalerpath = os.path.join(SCALER_DIR, f"scaler_{mode}.pkl")
        if os.path.exists(scalerpath):
            loaded_scalers = joblib.load(scalerpath)
            for sym in self.symbols:
                if sym in loaded_scalers:
                    self.scalers[sym] = loaded_scalers[sym]
                else:
                    logger.warning(f"⚠️ {sym} のスケーラーが見つかりません。")
                    self.scalers[sym] = None
        
        self.analyst_model = self._load_analyst_model()
        self.rl_trader = self._load_rl_model()

    def _load_analyst_model(self):
        actual_features_count = 32
        for scaler in self.scalers.values():
            if scaler is not None:
                actual_features_count = len(scaler.feature_names_in_)
                break
                
        logger.info(f"✅ テーブルデータの特徴量数を取得: {actual_features_count}次元")
        model = MultimodalFXmodel(num_tabular_features=actual_features_count).to(self.device)
        
        model_path = os.path.join(SAVE_MODEL_DIR, f"final_best_model_{self.mode}.pth")
        if not os.path.exists(model_path):
            model_path = os.path.join(SAVE_MODEL_DIR, f"model_{self.mode}.pth")

        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            model.load_state_dict(checkpoint.get('model_state_dict', checkpoint))
            model.eval()
            logger.info(f"✅ アナリストモデルをロードしました: {model_path}")
            # 💡 追加(2026-12-21の要望への対応): RLモデル側(log_model_summary)と
            # 同様に、教師あり学習モデルについてもファイルの更新日時(mtime)を明示する。
            mtime_str = datetime.fromtimestamp(os.path.getmtime(model_path)).isoformat(timespec="seconds")
            logger.info(
                f"   ファイルの更新日時(mtime): {mtime_str}"
                "(コピー方法によっては元の保存日時がそのまま引き継がれている場合があります)"
            )
            return model
        else:
            logger.error(f"❌ アナリストモデルが見つかりません: {model_path}")
            sys.exit()

    def _load_rl_model(self):
        rl_model_path = os.path.join(RL_MODEL_DIR, f"sac_portfolio_agent_{self.mode}.zip")
        vec_norm_path = os.path.join(RL_MODEL_DIR, f"vec_normalize.pkl") # train_portfolio_rl.pyの保存名に準拠
        
        if os.path.exists(rl_model_path):
            model = SAC.load(rl_model_path, device=self.device)
            logger.info(f"✨ 強化学習(ポートフォリオ)モデルをロードしました: {rl_model_path}")
            # 💡 追加(2026-11-21の調査で判明した問題への対応): 学習後半の不安定化で
            # 崩れた状態のモデルが「保存時刻が最も新しい」というだけで本番に使われて
            # しまう事故が起きないよう、test_portfolio.pyで--mark-as-bestを使って
            # 検証済みと記録されたモデルと内容(SHA256)が一致するか照合する。あわせて
            # ファイルの更新日時・学習ステップ数・学習データ期間もログに表示し、
            # 手動コピー運用でも目視で「意図したモデルか」を確認できるようにする。
            # 記録ファイル(best_model_record_{mode}.json)はRL_MODEL_DIR配下に
            # 手動で配置する想定(sac_portfolio_agent_{mode}.zip等と同じ場所)。
            # 不一致・未記録でも起動は止めない(ログで警告するのみ)。
            log_model_summary(model, rl_model_path, self.mode, local_dir=RL_MODEL_DIR)
        else:
            logger.error(f"❌ 強化学習モデルが見つかりません: {rl_model_path}")
            sys.exit()

        if os.path.exists(vec_norm_path):
            try:
                dummy_raw_env = DummyEnvForLoading(self.obs_shape, self.num_actions)
                dummy_venv = DummyVecEnv([lambda: dummy_raw_env])
                self.vec_normalize = VecNormalize.load(vec_norm_path, dummy_venv)
                self.vec_normalize.training = False 
                self.vec_normalize.norm_reward = False
                logger.info("📈 学習時の正規化統計情報を復元しました。")
            except Exception as e:
                logger.error(f"❌ VecNormalizeのロードエラー: {e}")
                self.vec_normalize = None

        return model

    def _get_current_position(self, symbol):
        positions = mt5.positions_get(symbol=self.broker_symbol.get(symbol, symbol))
        if positions is None or len(positions) == 0:
            return 0.0
        
        total_lots = 0.0
        for p in positions:
            if p.magic == MAGIC_NUMBER:
                if p.type == mt5.POSITION_TYPE_BUY:
                    total_lots += p.volume
                elif p.type == mt5.POSITION_TYPE_SELL:
                    total_lots -= p.volume
        return total_lots

    def _get_unrealized_pnl_ratio(self, symbol, balance):
        positions = mt5.positions_get(symbol=self.broker_symbol.get(symbol, symbol))
        if positions is None or len(positions) == 0:
            return 0.0
        total_profit = sum(p.profit for p in positions if p.magic == MAGIC_NUMBER)
        return total_profit / max(balance, 1e-8)

    def _compute_entry_threshold(self, sym):
        """
        💡 追加(2026-11-06): portfolio_env.py の _compute_entry_threshold と同じロジック。
        サンプルがENTRY_THRESHOLD_WINDOW分溢まっていなければ、安全重視で固定閾値
        (ENTRY_THRESHOLD_FALLBACK)にフォールバックする。
        """
        history = self.recent_abs_act_direction[sym]
        if len(history) < ENTRY_THRESHOLD_WINDOW:
            return ENTRY_THRESHOLD_FALLBACK
        return max(np.percentile(history, ENTRY_THRESHOLD_PERCENTILE), ENTRY_THRESHOLD_FLOOR)

    def _init_csv_log(self, path, headers):
        """💡 追加: 診断ログ用CSVを、無ければヘッダー付きで新規作成する"""
        if not os.path.exists(path):
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=headers)
                writer.writeheader()

    def _append_csv(self, path, headers, row):
        """💡 追加: 診断ログCSVへの1行追記(書き込み失敗はログのみ・トレード自体は継続させる)"""
        try:
            with open(path, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=headers)
                writer.writerow(row)
        except Exception as e:
            logger.error(f"⚠️ 診断ログの書き込みに失敗しました ({path}): {e}")

    def _write_decision_log(self, row):
        self._append_csv(self.decision_log_path, DECISION_LOG_HEADERS, row)

    def _write_trade_log(self, symbol, deal, outcome):
        row = {
            "timestamp": datetime.fromtimestamp(deal.time).strftime("%Y-%m-%d %H:%M:%S"),
            "symbol": symbol,
            "profit": deal.profit,
            "volume": deal.volume,
            "price": deal.price,
            "outcome": outcome,
        }
        self._append_csv(self.trade_log_path, TRADE_LOG_HEADERS, row)

    def _update_recent_losses(self):
        """
        portfolio_env.py の self.recent_losses(銘柄別・直近連敗数)をライブ側でも再現する。
        学習時はステップ内でSL/TP判定と同時に連敗数を更新できるが、ライブではブローカーが
        自動でSL/TPを執行するため、「前回チェック時にあったポジションが今回無くなっている」
        ことをもって決済を検知し、MT5の約定履歴からその決済が損失だったかを確認する。
        呼び出しごと(=学習時の1ステップに相当)に、全銘柄を0.9倍で減衰させる。
        """
        now = datetime.now()
        interval = INTERVAL_CONFIG.get(self.mode, 300)
        lookback_start = now - timedelta(seconds=interval * 3 + 3600)

        for sym in self.symbols:
            current_pos = self._get_current_position(sym)
            prev_pos = self._last_known_position.get(sym, 0.0)

            if prev_pos != 0.0 and current_pos == 0.0:
                try:
                    deals = mt5.history_deals_get(lookback_start, now, group=self.broker_symbol.get(sym, sym))
                except Exception as e:
                    deals = None
                    logger.warning(f"⚠️ [{sym}] 約定履歴の取得に失敗しました: {e}")

                if deals:
                    closing_deals = [d for d in deals if d.magic == MAGIC_NUMBER and d.entry == mt5.DEAL_ENTRY_OUT]
                    if closing_deals:
                        latest_deal = max(closing_deals, key=lambda d: d.time)
                        # 💡 追加: 勝敗を問わず決済結果を診断ログに記録する(従来は損失時のみ処理していた)
                        outcome = "win" if latest_deal.profit >= 0 else "loss"
                        self._write_trade_log(sym, latest_deal, outcome)
                        if latest_deal.profit < 0:
                            self.recent_losses[sym] = self.recent_losses.get(sym, 0.0) + 1.0
                            logger.info(f"📉 [{sym}] 決済損失を検知。連敗カウント: {self.recent_losses[sym]:.2f}")
                        else:
                            logger.info(f"📈 [{sym}] 決済利益を検知。損益: {latest_deal.profit:,.0f}円")

            self._last_known_position[sym] = current_pos

        for sym in self.symbols:
            self.recent_losses[sym] = self.recent_losses.get(sym, 0.0) * 0.9

    def _build_sac_observation(self):
        imgs_list = []
        tabs_list = []
        # 💡 B案: 銘柄埋め込み用のID。datafetch_modeltrain/model.py の SYMBOL_TO_ID を
        # 唯一の対応表として使い、学習側とライブ側でずれないようにする。
        symbol_id_list = [SYMBOL_TO_ID[sym] for sym in self.symbols]
        raw_dfs = {}

        image_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        for sym in self.symbols:
            live_data = get_live_features(self.broker_symbol.get(sym, sym), self.mode)
            if live_data is None:
                logger.warning(f"⚠️ {sym} のデータ取得失敗。観測生成をスキップします。")
                return None, None, None

            live_df, raw_df = live_data[0], live_data[1]
            raw_dfs[sym] = raw_df

            # テーブルデータ
            live_df_filled = live_df.ffill().bfill().fillna(1).tail(40)
            scaler = self.scalers.get(sym)
            try:
                scaled_data = scaler.transform(live_df_filled) if scaler else live_df_filled.values
            except:
                scaled_data = scaler.transform(live_df_filled.values) if scaler else live_df_filled.values
            tabs_list.append(torch.tensor(scaled_data, dtype=torch.float32).unsqueeze(0))

            # 画像データ生成（以前のボットのio.BytesIO方式を採用）
            buf = None
            try:
                buf = io.BytesIO()
                chart_df = raw_df.tail(60).copy()
                
                def extract_tf_df(df, prefix):
                    tf_cols = [c for c in df.columns if c.startswith(prefix)]
                    sub_df = df[['time'] + tf_cols].copy()
                    rename_map = {}
                    for c in tf_cols:
                        c_lower = str(c).lower()
                        if c_lower.endswith('open'): rename_map[c] = 'open'
                        elif c_lower.endswith('high'): rename_map[c] = 'high'
                        elif c_lower.endswith('low'): rename_map[c] = 'low'
                        elif c_lower.endswith('close'): rename_map[c] = 'close'
                    sub_df.rename(columns=rename_map, inplace=True)
                    sub_df.set_index('time', inplace=True)
                    return sub_df

                if self.mode == "short":
                    df_base = extract_tf_df(chart_df, "M5_")
                    df_mid = extract_tf_df(chart_df, "M15_")
                    df_long = extract_tf_df(chart_df, "M30_")
                elif self.mode == "medium":
                    df_base = extract_tf_df(chart_df, "M15_")
                    df_mid = extract_tf_df(chart_df, "H1_")
                    df_long = extract_tf_df(chart_df, "H4_")
                else:
                    df_base = extract_tf_df(chart_df, "H4_")
                    df_mid = extract_tf_df(chart_df, "D1_")
                    df_long = extract_tf_df(chart_df, "W1_")

                custom_style = mpf.make_mpf_style(base_mpf_style="charles", gridstyle=" ", facecolor="white", figcolor="white")
                ap = [mpf.make_addplot(df_mid, type="candle", panel=1), mpf.make_addplot(df_long, type="candle", panel=2)]
                
                fig, axes = mpf.plot(
                    df_base, type="candle", style=custom_style, addplot=ap,
                    panel_ratios=(1, 1, 1), figsize=(9.33, 9.33), axisoff=True,
                    returnfig=True, tight_layout=True
                )

                fig.savefig(buf, format='png', bbox_inches="tight", pad_inches=0.1, dpi=72)

                buf.seek(0)
                img_pil = Image.open(buf).convert("RGB")
                img_tensor = image_transform(img_pil).unsqueeze(0)

            except Exception as e:
                logger.error(f"画像生成エラー ({sym}): {e}")
                img_tensor = torch.zeros((1, 3, 224, 224), dtype=torch.float32)
            finally:
                # 💡 追加: 例外発生時(mpf.plot()の途中失敗など)もFigureが残り続けないよう、
                # 成功・失敗を問わず必ずクローズする。plt.close(fig)がtry内の成功パスにしか
                # 無かったため、画像生成に失敗するたびにFigureがpyplotのグローバル管理下に
                # 残り続け、長時間稼働(約2日)でのメモリ増加・OS再起動の主因と考えられる。
                plt.close('all')
                if buf is not None:
                    buf.close()

            imgs_list.append(img_tensor)

        imgs_tensor = torch.cat(imgs_list, dim=0).to(self.device)
        tabs_tensor = torch.cat(tabs_list, dim=0).to(self.device)
        symbol_id_tensor = torch.tensor(symbol_id_list, dtype=torch.long, device=self.device)

        with torch.no_grad():
            class_out, risk_out = self.analyst_model(imgs_tensor, tabs_tensor, symbol_id_tensor)
            probs = torch.softmax(class_out, dim=1).cpu().numpy()
            risk_vals = risk_out.cpu().numpy()

        account_info = mt5.account_info()
        if self.initial_balance is None: self.initial_balance = account_info.balance

        obs_list = [account_info.balance / self.initial_balance]
        # 💡 追加: モデル見直し用ログのため、分析モデルの生出力(prob_0/1/2, risk_val)を
        # 観測ベクトルとは別に、銘柄をキーとした辞書としても保持しておく。
        analyst_info = {}
        for i, sym in enumerate(self.symbols):
            obs_list.extend(probs[i])
            obs_list.append(risk_vals[i][0])
            obs_list.append(float(self._get_current_position(sym)))
            obs_list.append(self._get_unrealized_pnl_ratio(sym, account_info.balance))
            # 💡 portfolio_env.py ver209.0 と同じ並び順で、銘柄別の直近連敗数を末尾に追加
            obs_list.append(float(self.recent_losses.get(sym, 0.0)))

            analyst_info[sym] = {
                "prob_0": float(probs[i][0]),
                "prob_1": float(probs[i][1]),
                "prob_2": float(probs[i][2]),
                "risk_val": float(risk_vals[i][0]),
            }

        hybrid_obs_array = np.array([obs_list], dtype=np.float32)
        if self.vec_normalize is not None:
            normalized_obs = self.vec_normalize.normalize_obs(hybrid_obs_array)
            return normalized_obs, raw_dfs, analyst_info
        return hybrid_obs_array, raw_dfs, analyst_info

    def execute_trade_logic(self):

        # 💡 追加(2026-11-28の要望への対応): サイクルの頭で毎回balanceを確認し、
        # 起動時点のbalance(self.initial_balance)のEMERGENCY_STOP_BALANCE_RATIO
        # (既定40%)を下回っていたら、原因を問わず即座にプロセスを強制終了する。
        # 個別の安全弁(absolute_safety_cap・MAX_MARGIN_TO_EQUITY_RATIO等)をすべて
        # すり抜けた未知の不具合が今後発生しても、最終防衛ラインとして機能する。
        account_check = mt5.account_info()
        if account_check is not None:
            if self.initial_balance is None:
                self.initial_balance = account_check.balance
            elif account_check.balance < self.initial_balance * EMERGENCY_STOP_BALANCE_RATIO:
                logger.error(
                    f"🚨 緊急停止: balance({account_check.balance:,.0f})が起動時のbalance"
                    f"({self.initial_balance:,.0f})の{EMERGENCY_STOP_BALANCE_RATIO:.0%}を"
                    "下回りました。原因調査のため、システムを強制終了します。"
                )
                write_heartbeat(self.mode, "error", "緊急停止: balanceが閾値を下回った")
                sys.exit(1)

        # 💡 追加: VPS等の無人運用では、MT5の「アルゴリズム取引」が何らかの理由で
        # 無効化されたことに誰も気づけない。注文拒否で間接的に気づくのではなく、
        # サイクルの頭で毎回明示的にチェックし、無効なら重い推論処理自体を
        # スキップして明確にログへ残す。
        terminal_info = mt5.terminal_info()
        if terminal_info is not None and not terminal_info.trade_allowed:
            logger.error(
                "🛑 MT5の「アルゴリズム取引」が無効になっています。新規注文は送信されません。"
                "MT5ターミナルで有効化してください。このサイクルはスキップします。"
            )
            return

        # 💡 観測を作る前に、前回チェックからの決済(勝敗)を反映して連敗数を更新する
        self._update_recent_losses()

        logger.info("📡 ポートフォリオ全銘柄の相場データを取得・推論中...")
        obs, raw_dfs, analyst_info = self._build_sac_observation()
        if obs is None: return

        action, _ = self.rl_trader.predict(obs, deterministic=True)
        action = np.clip(np.array(action).flatten(), -1.0, 1.0)

        account = mt5.account_info()
        equity = account.equity if account else 1000.0
        balance = account.balance if account else 1000.0
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # 💡 追加: サイクル開始時点の銘柄別ポジションを1回だけまとめて取得する
        # (従来は銘柄ごとのループ内で毎回MT5に問い合わせていた)。この値は
        # log_row["position_before"]だけでなく、同時保有数の上限チェックにも使う。
        positions_before = {s: self._get_current_position(s) for s in self.symbols}
        concurrent_positions = sum(1 for p in positions_before.values() if p != 0)

        for i, sym in enumerate(self.symbols):
            act_direction = float(action[i*3])
            act_tp = float(action[i*3 + 1])
            act_sl = float(action[i*3 + 2])
            info = analyst_info.get(sym, {})

            # 💡 追加: モデル見直し用の判断ログの雛形。分岐ごとに decision を埋めて記録する。
            log_row = {
                "timestamp": now_str, "symbol": sym,
                "prob_0": info.get("prob_0"), "prob_1": info.get("prob_1"), "prob_2": info.get("prob_2"),
                "risk_val": info.get("risk_val"),
                "position_before": positions_before[sym],
                "unrealized_pnl_ratio": self._get_unrealized_pnl_ratio(sym, balance),
                "recent_losses": self.recent_losses.get(sym, 0.0),
                "act_direction": act_direction, "act_tp": act_tp, "act_sl": act_sl,
                "decision": "", "lot_size": "", "sl_dist": "", "tp_dist": "", "order_retcode": "",
                "equity": equity, "balance": balance,
                "atr": "", "risk_amount": "", "trade_tick_value": "", "trade_tick_size": "",
                "raw_lot_before_cap": "",
            }

            # 💡 追加(2026-11-06): portfolio_env.py の step() と同じく、ポジションの
            # 有無に関わらず毎サイクル、銘柄ごとの直近abs(act_direction)履歴に追加する
            # (動的エントリー閾値の計算に使う)。既存ポジション保持中でもここはスキップ
            # しない(portfolio_env.py側もポジション有無を問わず毎ステップ追加しているため、
            # ここでスキップすると学習・検証時より窓の埋まりが遅く・偏ったサンプルになる)。
            self.recent_abs_act_direction[sym].append(abs(act_direction))

            if log_row["position_before"] != 0.0:
                log_row["decision"] = "existing_position"
                self._write_decision_log(log_row)
                logger.debug(f"[{sym}] 既存ポジション保持中。AIの新規判断をスキップし、TP/SLに任せます。")
                continue

            # 💡 サーキットブレーカー: 直近連敗数が閾値以上の銘柄は新規エントリーを見送る
            loss_streak = self.recent_losses.get(sym, 0.0)
            if loss_streak >= CIRCUIT_BREAKER_THRESHOLD:
                log_row["decision"] = "circuit_breaker"
                self._write_decision_log(log_row)
                logger.warning(f"🛑 [{sym}] サーキットブレーカー作動中(直近連敗数: {loss_streak:.2f})。新規エントリーを見送ります。")
                continue

            # 💡 修正(2026-11-06): 固定値0.2から、portfolio_env.pyと同じ動的閾値に変更。
            threshold = self._compute_entry_threshold(sym)
            if abs(act_direction) <= threshold:
                log_row["decision"] = "below_threshold"
                self._write_decision_log(log_row)
                continue

            # 💡 追加: 同時保有銘柄数が上限に達している場合は新規エントリーを見送る
            # (急な値動きへの対策。複数銘柄が同時にシグナルを出した場合の相関リスクを押える)。
            if concurrent_positions >= MAX_CONCURRENT_POSITIONS:
                log_row["decision"] = "max_concurrent_positions"
                self._write_decision_log(log_row)
                logger.warning(
                    f"🛑 [{sym}] 同時保有上限({MAX_CONCURRENT_POSITIONS}銘柄)に到達中のため、新規エントリーを見送ります。"
                )
                continue

            # 💡 追加: このサイクル内で以降の銘柄を判定する際、今回これから送る注文も
            # 「保有数」に数える(同一サイクル内の複数同時エントリーで上限を超えないようにする)。
            # 実際の約定結果(拒否等)に関わらず先に加算する、安全側に倒した数え方。
            concurrent_positions += 1

            direction_sign = 1.0 if act_direction > 0 else -1.0

            base_tf = "M5" if self.mode == "short" else "M15" if self.mode == "medium" else "H4"
            tf = "M15" if self.mode == "short" else "H4" if self.mode == "medium" else "D1"
            current_close = raw_dfs[sym][f"{base_tf}_close"].iloc[-1]
            atr = raw_dfs[sym].get(f"{tf}_ATR", current_close * 0.005)
            if isinstance(atr, pd.Series): atr = atr.iloc[-1]
            # 💡 追加(2026-11-24の検証への対応): 列自体は存在していても、起動直後で
            # rolling(window=14)に必要な本数がまだ溜まっていない場合、最後の値がNaNの
            # ままここまで来てしまう(.get()の既定値は列が丸ごと無い場合にしか効かない)。
            # NaNのままsl_dist以降の計算に伝播すると、ロットサイズ計算が未定義動作に
            # なりかねないため、ここで明示的にフォールバックする。
            if pd.isna(atr):
                atr = current_close * 0.005
                logger.warning(f"⚠️ [{sym}] ATRがNaNのため、フォールバック値({atr:.5f})を使用します。")

            # Envと完全に一致したTP/SL距離の計算
            sl_dist = atr * (1.0 + (act_sl + 1.0))
            tp_dist = atr * (1.0 + (act_tp + 1.0) * 2)

            # Envと同じ最低リスクリワード比(MIN_RR_RATIO倍)のクランプ
            min_tp_dist = sl_dist * MIN_RR_RATIO
            if tp_dist < min_tp_dist:
                tp_dist = min_tp_dist

            # Envと完全に一致した動的ロット計算（リスクRISK_PER_TRADE_PCTベース）
            risk_amount = equity * RISK_PER_TRADE_PCT * abs(act_direction)

            symbol_info = mt5.symbol_info(self.broker_symbol.get(sym, sym))
            if symbol_info and symbol_info.trade_tick_size > 0:
                loss_per_price_unit = symbol_info.trade_tick_value / symbol_info.trade_tick_size
                loss_for_this_trade = sl_dist * loss_per_price_unit
                raw_lot = risk_amount / max(loss_for_this_trade, 1e-5)
                log_row["raw_lot_before_cap"] = raw_lot
                raw_lot = min(raw_lot, MAX_LOT_SIZE)

                step = symbol_info.volume_step
                target_pos = round(raw_lot / step) * step
                target_pos = max(symbol_info.volume_min, min(target_pos, symbol_info.volume_max))

                log_row["trade_tick_value"] = symbol_info.trade_tick_value
                log_row["trade_tick_size"] = symbol_info.trade_tick_size
            else:
                target_pos = 0.01

            log_row["lot_size"] = target_pos
            log_row["sl_dist"] = sl_dist
            log_row["tp_dist"] = tp_dist
            log_row["atr"] = atr
            log_row["risk_amount"] = risk_amount

            if direction_sign > 0:
                retcode = self._send_order(sym, mt5.ORDER_TYPE_BUY, target_pos, tp_dist, sl_dist)
            else:
                retcode = self._send_order(sym, mt5.ORDER_TYPE_SELL, target_pos, tp_dist, sl_dist)

            log_row["order_retcode"] = retcode
            log_row["decision"] = "order_sent" if retcode == mt5.TRADE_RETCODE_DONE else "order_rejected"
            self._write_decision_log(log_row)

        # 💡 追加: サイクルごとの明示的なガベージコレクション + メモリ使用量の可視化。
        # plt.close('all')の修正で主因は解消される想定だが、切り分け・再発検知のための保険。
        gc.collect()
        if psutil is not None:
            try:
                mem_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
                logger.info(f"🧠 プロセスメモリ使用量: {mem_mb:,.1f} MB")
            except Exception:
                pass

    def _send_order(self, symbol, order_type, lots, tp_dist, sl_dist):
        if lots < 0.01: return None

        # 💡 追加(2026-11-25): 呼び出し元はカノニカル名(例: "GOLD")を渡すため、
        # MT5への問い合わせ・発注はすべてここで一度だけブローカー側の実際の銘柄名に
        # 変換する(以降、このメソッド内のsymbolは常にブローカー側名として扱われる)。
        symbol = self.broker_symbol.get(symbol, symbol)

        account = mt5.account_info()
        # 💡 移動(2026-11-24): 下の独立防衛フィルターでも価格(price)が必要なため、
        # 従来ここより後ろにあったtick取得を先に行う(挙動は変わらない)。
        tick = mt5.symbol_info_tick(symbol)
        price = tick.ask if order_type == mt5.ORDER_TYPE_BUY else tick.bid
        if account is not None:
            equity = account.equity
            symbol_info_cap = mt5.symbol_info(symbol)

            # 💡 修正: 旧実装は「資甐1000ドル/10万円あたり固定ロット」という、
            # SL距離(sl_dist)を一切考慮しない静的な上限だった。このため、GOLDのように
            # ATRに応じてSL距離が広がる場面で、実際のリスクが意図した2%を大きく
            # 超過していた(実測でリスク6.9%〜12.2%、最大約6倍)。
            # execute_trade_logic()のRISK_PER_TRADE_PCTリスク計算と同じ sl_dist 連動の
            # ロジックで、その2倍を「通常あり得ないはずの異常値」に対する最終防衛ラインとする。
            # 💡 修正(2026-11-06): RISK_PER_TRADE_PCTを2%→7%に変更したため、この上限も
            # 連動して更新する(0.04のまま据え置くと、7%を狙った通常の注文がすべて
            # この「異常値用」の上限に毎回引っかかり、変更が実質無効化されてしまうため)。
            MAX_RISK_PCT_HARD_CAP = RISK_PER_TRADE_PCT * 2
            if symbol_info_cap and symbol_info_cap.trade_tick_size > 0 and sl_dist > 0:
                loss_per_price_unit = symbol_info_cap.trade_tick_value / symbol_info_cap.trade_tick_size
                loss_for_this_trade_per_lot = sl_dist * loss_per_price_unit
                absolute_safety_cap = max(0.01, round((equity * MAX_RISK_PCT_HARD_CAP) / max(loss_for_this_trade_per_lot, 1e-5), 2))
            else:
                # symbol_info や sl_dist が取得できない場合の最終フォールバック(従来の静的上限)
                currency = getattr(account, 'currency', 'USD')
                base_unit = 1000.0 if currency == "USD" else 100000.0
                safety_multiplier = 0.02 if ("GOLD" in symbol or "XAU" in symbol) else 0.10
                absolute_safety_cap = max(0.01, round((equity / base_unit) * safety_multiplier, 2))

            if lots > absolute_safety_cap:
                logger.warning(f"⚠️ [{symbol}] 防衛フィルター作動: AIの要求ロットを {absolute_safety_cap:.2f} Lot に制限。")
                lots = absolute_safety_cap

            # 💡 追加(2026-11-24の検証への対応): 上の防衛フィルターはtrade_tick_value/
            # trade_tick_sizeを使った計算式を共有しているため、この値自体が異常・誤りで
            # あった場合は防衛フィルターも同時に無効化されてしまう(2026-11-24のGOLD
            # 1.8ロット事故で確認された構造的弱点)。mt5.order_calc_margin()はtick_value/
            # tick_sizeとは別のMT5サブシステム(証拠金計算エンジン)で、通貨換算も内部で
            # 行われるため、account.equityと単位が揃った値を自前の為替換算なしで取得できる。
            try:
                required_margin = mt5.order_calc_margin(order_type, symbol, lots, price)
            except Exception as e:
                required_margin = None
                logger.warning(f"⚠️ [{symbol}] order_calc_marginの呼び出しに失敗しました: {e}")

            if required_margin is not None:
                max_margin = equity * MAX_MARGIN_TO_EQUITY_RATIO
                if required_margin > max_margin and required_margin > 0:
                    capped_lots = max(0.01, round(lots * (max_margin / required_margin), 2))
                    logger.warning(
                        f"⚠️ [{symbol}] 独立防衛フィルター作動: 必要証拠金({required_margin:,.0f})が"
                        f"資産の{MAX_MARGIN_TO_EQUITY_RATIO:.0%}({max_margin:,.0f})を超えるため、"
                        f"ロットを{lots:.2f}から{capped_lots:.2f}に制限します。"
                    )
                    lots = capped_lots
        
        tp_price = price + tp_dist if order_type == mt5.ORDER_TYPE_BUY else price - tp_dist
        sl_price = price - sl_dist if order_type == mt5.ORDER_TYPE_BUY else price + sl_dist

        filling_type = self.get_filling_mode(symbol)
        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": round(float(lots), 2),
            "type": order_type,
            "price": price,
            "sl": sl_price, 
            "tp": tp_price, 
            "deviation": 20,
            "magic": MAGIC_NUMBER,
            "comment": "Portfolio SAC",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": filling_type,
        }

        result = mt5.order_send(request)
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(f"❌ [{symbol}] 注文拒否。エラー: {result.retcode}")
        else:
            t_str = "BUY" if order_type == mt5.ORDER_TYPE_BUY else "SELL"
            logger.info(f"✨ [{symbol}] 新規注文成功: {t_str} {lots:.2f} Lot")
        return result.retcode
    def get_filling_mode(self, symbol):
        """XM対応版：ブローカーがサポートしている注文実行モードを取得・補正"""
        symbol_info = mt5.symbol_info(symbol)
        
        # 情報が取得できない場合のデフォルト
        if symbol_info is None:
            return mt5.ORDER_FILLING_IOC
            
        filling_flags = symbol_info.filling_mode
        
        # 1. サーバーが明示的に許可しているモードを判定 (XMではIOCが通りやすい)
        if filling_flags & mt5.ORDER_FILLING_IOC:
            return mt5.ORDER_FILLING_IOC
        elif filling_flags & mt5.ORDER_FILLING_FOK:
            return mt5.ORDER_FILLING_FOK
            
        # 2. フラグが0（設定なし）の場合の「XM向け」強力なフォールバック
        
        return mt5.ORDER_FILLING_IOC


# 💡 追加: VPS等の無人運用を想定した補助関数群。
# コンソールが見えない環境でも後から状態を追跡できるよう、ログファイル出力と
# 「直近サイクルの状態」を記録するハートビートファイルを用意する。

def setup_file_logging(mode):
    log_path = os.path.join(LOG_DIR, f"bot_{mode}.log")
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logging.getLogger().addHandler(file_handler)
    logger.info(f"📝 ログファイル: {log_path}")


def write_session_log(mode, broker_symbols):
    """
    💡 追加(2026-11-25の要望への対応): ブローカーを乗り換えても過去のテスト結果
    (decision_log/trade_log/bot.log)は削除せず蓄積し続けたいが、どの行から
    ブローカー・セッションが変わったのかを後から判別できる記録が必要。
    起動のたびに(ブローカーを変えたかどうかに関わらず)session_log_{mode}.csvに
    1行だけ追記する(decision_log/trade_logの既存スキーマは変更しない。列数が
    食い違って既存ファイルが壊れるのを避けるため、専用の別ファイルに分離する)。
    """
    path = os.path.join(LOG_DIR, f"session_log_{mode}.csv")
    if not os.path.exists(path):
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=SESSION_LOG_HEADERS).writeheader()

    company = server = login = None
    try:
        account = mt5.account_info()
        if account is not None:
            company, server, login = account.company, account.server, account.login
    except Exception as e:
        logger.warning(f"⚠️ account_infoの取得に失敗しました(セッションログ用): {e}")

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "broker_company": company, "broker_server": server, "login": login,
        "mode": mode,
        "resolved_symbols": "; ".join(f"{k}={v}" for k, v in broker_symbols.items()),
    }
    try:
        with open(path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=SESSION_LOG_HEADERS).writerow(row)
    except Exception as e:
        logger.error(f"⚠️ セッションログの書き込みに失敗しました ({path}): {e}")

    logger.info(
        "🆕🆕🆕 新しいセッションを開始します 🆕🆕🆕 "
        f"ブローカー={company} / サーバー={server} / ログイン={login} / モード={mode}"
    )
    logger.info(f"   解決された銘柄: {row['resolved_symbols']}")


def write_heartbeat(mode, status, detail=""):
    """
    直近サイクルの状態をJSONファイルに書き出す。外部の監視(Task Scheduler・
    別プロセスの監視スクリプト等)から「ボットが生きているか・直近の状態」を
    確認するために使う。書き込み自体の失敗はログのみに留め、トレード処理を
    止めない。
    """
    path = os.path.join(LOG_DIR, f"heartbeat_{mode}.json")

    equity = None
    try:
        account = mt5.account_info()
        if account is not None:
            equity = account.equity
    except Exception:
        pass

    mem_mb = None
    if psutil is not None:
        try:
            mem_mb = psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
        except Exception:
            pass

    data = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "status": status,
        "detail": detail,
        "pid": os.getpid(),
        "equity": equity,
        "memory_mb": mem_mb,
    }
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False)
    except Exception as e:
        logger.error(f"⚠️ heartbeatファイルの書き込みに失敗しました: {e}")


def run_trading_loop(bot, interval, mode):
    """MT5接続が生きている前提での、通常のトレードサイクル繰り返し処理。"""
    while True:
        if not mt5.terminal_info():
            if not mt5.initialize():
                logger.error("MT5への再接続に失敗しました。60秒後に再試行します。")
                write_heartbeat(mode, "error", "MT5再接続失敗")
                time.sleep(60)
                continue

        try:
            bot.execute_trade_logic()
            write_heartbeat(mode, "ok")
        except Exception as e:
            logger.error(f"❌ トレードループエラー: {e}")
            traceback.print_exc()
            write_heartbeat(mode, "error", str(e))

        # 次の「interval分の倍数」の時刻を計算して、そこまで待機する
        now = datetime.now()
        interval_minutes = interval // 60
        minutes_to_add = interval_minutes - (now.minute % interval_minutes)
        next_run = now.replace(second=0, microsecond=0) + timedelta(minutes=minutes_to_add)

        sleep_time = (next_run - now).total_seconds()
        logger.info(f"💤 次の確定足({next_run.strftime('%H:%M:00')})まで {sleep_time:.1f} 秒待機します...")

        time.sleep(sleep_time)


def main():
    print("========================================")
    print(" 🌍 ポートフォリオ強化学習 自動売買システム")
    print("========================================")

    # 学習時と「完全一致」の順番
    TARGET_SYMBOLS = ["GBPUSD", "EURUSD", "USDJPY", "AUDUSD", "GBPJPY", "EURJPY", "GOLD"]

    mode_input = input("実行モード（時間軸）を入力してください (short/medium/long) [デフォルト: short]: ").strip()
    mode = mode_input if mode_input else "short"

    print("\n--- 起動設定 ---")
    print(f"対象銘柄: {', '.join(TARGET_SYMBOLS)}")
    print(f"モード  : {mode}")
    print("----------------")

    setup_file_logging(mode)

    # 💡 追加: VPS等の無人運用では、プロセスが落ちても誰も再起動できない。
    # MT5接続・ボット初期化を含め、予期しない例外が起きてもプロセスごとは
    # 終了させず、ログ・heartbeatを残して自動的に再試行し続ける
    # (手動停止=Ctrl+Cのみプロセスを終了させる)。
    while True:
        try:
            if not mt5.initialize():
                logger.error("MT5の初期化に失敗しました。60秒後に再試行します。")
                write_heartbeat(mode, "error", "MT5初期化失敗")
                time.sleep(60)
                continue

            # 💡 追加(2026-11-25の要望への対応): ブローカーを乗り換えると銘柄名の表記が
            # 異なる場合がある(GOLD→XAUUSD、USDJPY→USDJPYz等)ため、カノニカル名
            # (TARGET_SYMBOLS)に対応する実際のブローカー側銘柄名を自動検索する。
            try:
                broker_symbols = resolve_broker_symbols(TARGET_SYMBOLS)
            except Exception as e:
                logger.error(f"❌ 銘柄名の自動解決に失敗しました。60秒後に再試行します: {e}")
                write_heartbeat(mode, "error", "銘柄名解決失敗")
                time.sleep(60)
                continue

            # 💡 追加(2026-11-25の要望への対応): ブローカーを変更しても過去のログは
            # 削除しない運用のため、起動のたびにどのブローカー・サーバーに接続したかを
            # タイムスタンプ付きで記録する(詳細はwrite_session_log参照)。
            write_session_log(mode, broker_symbols)

            symbol_select_ok = True
            for sym in TARGET_SYMBOLS:
                broker_sym = broker_symbols[sym]
                if not mt5.symbol_select(broker_sym, True):
                    logger.error(f"❌ {sym}({broker_sym}) をMT5の気配値に追加できませんでした。60秒後に再試行します。")
                    symbol_select_ok = False
                    break
            if not symbol_select_ok:
                write_heartbeat(mode, "error", "銘柄選択失敗")
                time.sleep(60)
                continue

            logger.info("⏳ MT5サーバーから過去データを同期しています。5秒お待ちください...")
            time.sleep(5)
            for sym in TARGET_SYMBOLS:
                mt5.symbol_info_tick(broker_symbols[sym])

            bot = PortfolioFXTradingBot(symbols=TARGET_SYMBOLS, mode=mode, broker_symbols=broker_symbols)
            interval = INTERVAL_CONFIG.get(mode, 300)

            logger.info(f"=== 稼働開始 (更新間隔: {interval}秒) ===")
            run_trading_loop(bot, interval, mode)

        except KeyboardInterrupt:
            logger.info("システムが手動で停止されました。")
            break
        except Exception as e:
            logger.error(f"❌ 想定外のエラーが発生したため。60秒後に再起動します: {e}")
            traceback.print_exc()
            write_heartbeat(mode, "error", str(e))
            time.sleep(60)
        finally:
            mt5.shutdown()


if __name__ == "__main__":
    main()
