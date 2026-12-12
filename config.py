"""專案設定：從環境變數（.env）讀取模型、模式、預算等設定。

所有 API key 只從環境變數讀取，不寫死在程式碼裡。
其他模組一律透過 `from config import settings` 取得設定。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

# 專案根目錄與資料夾
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
# 回放資料夾；可用 REPLAY_DATA_DIR 覆寫（整合測試用）
REPLAY_DIR = Path(os.getenv("REPLAY_DATA_DIR") or DATA_DIR / "replay")
SKILLS_DIR = BASE_DIR / "skills"
USAGE_LOG_PATH = DATA_DIR / "usage_log.csv"
# 自動模式的族群定義（可自行編輯）
THEMES_PATH = Path(os.getenv("THEMES_PATH") or BASE_DIR / "themes.json")

# 載入 .env（若不存在也不會報錯；已存在的系統環境變數優先）
load_dotenv(BASE_DIR / ".env")

# 模擬帳戶檔；可用 PAPER_ACCOUNT_PATH 覆寫（整合測試時避免動到正式帳戶）
ACCOUNT_PATH = Path(os.getenv("PAPER_ACCOUNT_PATH") or DATA_DIR / "paper_account.json")

VALID_PROVIDERS = ("azure", "ollama")
VALID_MODES = ("live", "replay")


def _get_bool(name: str, default: bool) -> bool:
    """讀取布林值環境變數，接受 true/false/1/0/yes/no。"""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _get_choice(name: str, default: str, choices: tuple[str, ...]) -> str:
    """讀取限定選項的環境變數，不合法時直接報錯，避免設定打錯卻沒發現。"""
    value = (os.getenv(name) or default).strip().lower()
    if value not in choices:
        raise ValueError(f"{name}={value!r} 不合法，必須是 {choices} 之一")
    return value


@dataclass
class Settings:
    """集中管理的設定值。測試時可直接建立 Settings(...) 覆寫。"""

    # ===== 模型 =====
    model_provider: str = "azure"
    azure_endpoint: str = ""
    azure_api_key: str = field(default="", repr=False)  # repr=False：印出設定時不洩漏金鑰
    azure_deployment: str = ""
    azure_orchestrator_deployment: str = ""
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:7b"

    # ===== 模式 =====
    mode: str = "replay"

    # ===== 預算控管 =====
    budget_limit_usd: float = 90.0
    price_input_per_1m: float = 0.25
    price_output_per_1m: float = 2.00
    price_cached_input_per_1m: float = 0.025
    price_web_search_per_1k: float = 10.0   # 網路搜尋工具每 1000 次呼叫（請以 Azure 實際牌價為準）
    max_web_searches: int = 2               # 新聞 Agent 每次最多搜尋次數（由 API 強制，不只靠提示詞）
    max_agent_rounds: int = 8
    auto_analysis_interval_min: int = 30    # 自動模式每輪間隔（分鐘），限制在 15～60

    # ===== 人機協作 / 模擬帳戶 =====
    require_order_confirmation: bool = True
    initial_cash_twd: float = 1_000_000
    allow_odd_lot: bool = True              # 是否允許零股（非 1000 股倍數）
    allow_after_hours_orders: bool = False  # 非交易時段是否允許即時模式模擬下單（開發測試用）
    commission_discount: float = 1.0        # 手續費折扣，例如 6 折填 0.6

    # ===== 風控規則（由 tools/risk_rules.py 以程式檢查）=====
    max_position_pct: float = 0.20          # 單一個股占總資產上限
    max_total_exposure_pct: float = 0.80    # 全部持股占總資產上限
    stop_loss_pct: float = 8.0              # 停損：虧損達此百分比
    take_profit_pct: float = 15.0           # 停利：獲利達此百分比
    max_orders_per_day: int = 10            # 每日成交筆數上限
    risk_approval_ttl_min: int = 10         # 風控核准單號有效分鐘數
    target_position_pct: float = 0.10       # 買進時的目標部位（占總資產），實際股數由程式計算
    replay_symbols: tuple[str, ...] = ("2330", "2317", "2454", "2884", "2881", "2603", "2412", "0050")
    # ---- 自動模式（autopilot） ----
    auto_max_picks: int = 3                 # 每輪最多完整分析幾檔（不含停損／停利出場）
    auto_daily_budget_usd: float = 1.5      # 即時自動模式每天的花費上限
    auto_screen_top_n: int = 0              # （選填）另外從盤後資料依成交金額取前 N 檔當候選；0 表示不用
    auto_holding_review_hours: int = 72     # 狀況穩定的持股多久例行重新分析一次（小時）
    auto_top_themes: int = 3                # 強勢族群取前幾名
    auto_theme_members: int = 4             # 每個強勢族群取漲幅前幾名成員
    watchlist_symbols: tuple[str, ...] = () # 自選清單（每輪必看）；預設空的，由強勢族群決定候選
    auto_cooldown_min: int = 120            # 同一檔股票分析後，多久內不再重複分析
    news_cache_enabled: bool = True         # 新聞結果每檔每天只搜尋一次

    @property
    def watchlist(self) -> tuple[str, ...]:
        """自選清單（WATCHLIST）：自動模式每輪必看的股票，預設空的。"""
        return self.watchlist_symbols

    @property
    def orchestrator_deployment(self) -> str:
        """協調者使用的部署名稱；未另外指定時沿用 mini 模型。"""
        return self.azure_orchestrator_deployment or self.azure_deployment

    def missing_azure_settings(self) -> list[str]:
        """回傳缺少的 Azure 設定名稱，供啟動時提示使用者。"""
        missing = []
        if not self.azure_endpoint:
            missing.append("AZURE_OPENAI_ENDPOINT")
        if not self.azure_api_key:
            missing.append("AZURE_OPENAI_API_KEY")
        if not self.azure_deployment:
            missing.append("AZURE_OPENAI_CHAT_DEPLOYMENT_NAME")
        return missing


def load_settings() -> Settings:
    """從環境變數建立 Settings。"""
    return Settings(
        model_provider=_get_choice("MODEL_PROVIDER", "azure", VALID_PROVIDERS),
        azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", ""),
        azure_api_key=os.getenv("AZURE_OPENAI_API_KEY", ""),
        azure_deployment=os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT_NAME", ""),
        azure_orchestrator_deployment=os.getenv("AZURE_OPENAI_ORCHESTRATOR_DEPLOYMENT_NAME", ""),
        ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"),
        mode=_get_choice("MODE", "replay", VALID_MODES),
        budget_limit_usd=_get_float("BUDGET_LIMIT_USD", 90.0),
        price_input_per_1m=_get_float("PRICE_INPUT_PER_1M", 0.25),
        price_output_per_1m=_get_float("PRICE_OUTPUT_PER_1M", 2.00),
        price_cached_input_per_1m=_get_float("PRICE_CACHED_INPUT_PER_1M", 0.025),
        price_web_search_per_1k=_get_float("PRICE_WEB_SEARCH_PER_1K", 10.0),
        max_web_searches=_get_int("MAX_WEB_SEARCHES", 2),
        max_agent_rounds=_get_int("MAX_AGENT_ROUNDS", 8),
        auto_analysis_interval_min=min(60, max(15, _get_int("AUTO_ANALYSIS_INTERVAL_MIN", 30))),
        require_order_confirmation=_get_bool("REQUIRE_ORDER_CONFIRMATION", True),
        initial_cash_twd=_get_float("INITIAL_CASH_TWD", 1_000_000),
        allow_odd_lot=_get_bool("ALLOW_ODD_LOT", True),
        allow_after_hours_orders=_get_bool("ALLOW_AFTER_HOURS_ORDERS", False),
        commission_discount=_get_float("COMMISSION_DISCOUNT", 1.0),
        max_position_pct=_get_float("MAX_POSITION_PCT", 0.20),
        max_total_exposure_pct=_get_float("MAX_TOTAL_EXPOSURE_PCT", 0.80),
        stop_loss_pct=_get_float("STOP_LOSS_PCT", 8.0),
        take_profit_pct=_get_float("TAKE_PROFIT_PCT", 15.0),
        max_orders_per_day=_get_int("MAX_ORDERS_PER_DAY", 10),
        risk_approval_ttl_min=_get_int("RISK_APPROVAL_TTL_MIN", 10),
        target_position_pct=_get_float("TARGET_POSITION_PCT", 0.10),
        replay_symbols=tuple(x.strip() for x in os.getenv(
            "REPLAY_SYMBOLS", "2330,2317,2454,2884,2881,2603,2412,0050").split(",") if x.strip()),
        auto_max_picks=min(5, max(1, _get_int("AUTO_MAX_PICKS", 3))),
        auto_daily_budget_usd=_get_float("AUTO_DAILY_BUDGET_USD", 1.5),
        auto_screen_top_n=_get_int("AUTO_SCREEN_TOP_N", 0),
        auto_holding_review_hours=min(240, max(1, _get_int("AUTO_HOLDING_REVIEW_HOURS", 72))),
        auto_top_themes=_get_int("AUTO_TOP_THEMES", 3),
        auto_theme_members=_get_int("AUTO_THEME_MEMBERS", 4),
        watchlist_symbols=tuple(x.strip() for x in os.getenv("WATCHLIST", "").split(",") if x.strip()),
        auto_cooldown_min=_get_int("AUTO_COOLDOWN_MIN", 120),
        news_cache_enabled=_get_bool("NEWS_CACHE_ENABLED", True),
    )


# 全域設定物件
settings = load_settings()


def set_mode(mode: str) -> None:
    """切換 live／replay 模式（介面一鍵切換用）。

    同時寫入環境變數，之後啟動的 MCP Server 子行程會繼承新的模式。
    """
    if mode not in VALID_MODES:
        raise ValueError(f"mode 只能是 {VALID_MODES}")
    settings.mode = mode
    os.environ["MODE"] = mode


def account_path(mode: str | None = None) -> Path:
    """模擬帳戶檔：回放模式用獨立的帳戶檔（檔名加 _replay），不和即時模式的交易混在一起。"""
    mode = mode or settings.mode
    if mode == "replay":
        return ACCOUNT_PATH.with_name(f"{ACCOUNT_PATH.stem}_replay{ACCOUNT_PATH.suffix}")
    return ACCOUNT_PATH
