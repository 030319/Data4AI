"""
Stock News Fetcher Mapper

通过 AKShare 的东方财富接口（stock_news_em）批量拉取股票个股新闻，
将一条"股票代码"样本展开（flat_map）为多条"新闻"样本。

原始逻辑（get_news）：
  for page in range(1, max_page):
      df_list.append(stock_news_em(symbol, page))
  return pd.concat(df_list)

stock_news_em 返回字段（东方财富）：
  关键词 | 新闻标题 | 新闻内容 | 发布时间 | 文章来源 | 新闻链接

迁移策略：
  - 算子类型：Mapper，声明 _batched_op = True 实现 flat_map
  - 输入样本：包含股票代码（symbol_key 字段）的记录
  - 输出样本：每条新闻扩展为一条独立记录，包含所有新闻字段
    及 text 字段（供框架索引）

依赖：akshare >= 1.10.0
  pip install akshare --upgrade

迁移自：get_news(symbol, max_page=3) in FinGPT data pipeline
来源项目：https://github.com/AI4Finance-Foundation/FinGPT
"""

import time

from data_juicer.ops.base_op import OPERATORS, Mapper
from data_juicer.utils.lazy_loader import LazyLoader

# 延迟加载，避免未安装时 import 失败
ak = LazyLoader("akshare")
pd = LazyLoader("pandas")

OP_NAME = "stock_news_fetcher_mapper"

# AKShare stock_news_em 返回的标准列名
_NEWS_COLUMNS = ["关键词", "新闻标题", "新闻内容", "发布时间", "文章来源", "新闻链接"]


@OPERATORS.register_module(OP_NAME)
class StockNewsFetcherMapper(Mapper):
    """
    通过 AKShare 东方财富接口拉取个股新闻的 flat_map Mapper 算子。

    本算子将输入数据集中每条含有股票代码的记录，扩展为多条新闻记录。
    每条输出记录包含原始字段及从 AKShare 获取的新闻字段。

    **flat_map 说明**：声明 ``_batched_op = True`` 后，
    ``process_batched`` 接收一批样本（列存储字典），返回同样格式的
    扩展后字典，记录条数从 N 条变为 N × 每支股票新闻数条。

    **AKShare 接口说明**：

    - 接口：``ak.stock_news_em(symbol)``
    - 数据源：东方财富 https://so.eastmoney.com/news/s
    - 返回字段：关键词、新闻标题、新闻内容、发布时间、文章来源、新闻链接
    - 限量：每次调用返回当日最近 100 条新闻

    示例：

    .. code-block:: text

        输入：{"text": "000001", "symbol": "000001", "name": "平安银行"}
        输出（多条）：
          {"text": "平安银行Q3净利润同比增长...", "symbol": "000001",
           "新闻标题": "平安银行Q3净利润同比增长...", "新闻内容": "...",
           "发布时间": "2024-01-15 09:30:00", "文章来源": "证券时报",
           "新闻链接": "http://...", "name": "平安银行"}

    :param symbol_key: 输入样本中存储股票代码的字段名，默认 ``text``。
    :param max_page: 最大爬取页数（原始参数），注意当前 AKShare 接口
        ``stock_news_em`` 不支持分页参数，本参数保留用于兼容原始逻辑
        及未来扩展，当前实际调用一次接口，默认 3。
    :param text_output_field: 输出记录中 ``text`` 字段的内容来源，
        可选 ``新闻标题`` 或 ``新闻内容``，默认 ``新闻标题``。
    :param request_interval: 每次 API 调用之间的间隔秒数（防止被封），
        默认 0.5 秒。
    :param skip_on_error: 调用接口失败时是否跳过该股票（True）还是
        抛出异常（False），默认 True。
    :param extra_fields: 需要从原始样本透传到输出记录的额外字段列表，
        默认传递所有已有字段。
    """

    # flat_map 模式：process_batched 返回条数与输入不同
    _batched_op = True

    # 声明额外依赖，支持 Ray 集群自动安装
    _requirements = ["akshare"]

    def __init__(
        self,
        symbol_key: str = "text",
        max_page: int = 3,
        text_output_field: str = "新闻标题",
        request_interval: float = 0.5,
        skip_on_error: bool = True,
        extra_fields: list[str] | None = None,
        *args,
        **kwargs,
    ):
        """
        初始化 StockNewsFetcherMapper。

        :param symbol_key: 股票代码字段名，默认 'text'。
        :param max_page: 最大爬取页数（兼容原始接口，实际当前不分页），默认 3。
        :param text_output_field: text 字段内容来源，默认 '新闻标题'。
        :param request_interval: API 调用间隔秒数，默认 0.5。
        :param skip_on_error: 接口报错时是否跳过，默认 True。
        :param extra_fields: 需透传的原始字段列表，None 表示透传全部字段。
        :param args: 额外位置参数。
        :param kwargs: 额外关键字参数。
        """
        super().__init__(*args, **kwargs)
        self.symbol_key = symbol_key
        self.max_page = max_page
        self.text_output_field = text_output_field
        self.request_interval = request_interval
        self.skip_on_error = skip_on_error
        self.extra_fields = extra_fields

    def _fetch_news(self, symbol: str) -> list[dict]:
        """
        调用 AKShare 接口爬取指定股票的新闻列表。

        与原始 ``get_news`` 逻辑对应：
        - 原始使用 ``stock_news_em(symbol, page)`` 多页循环
        - 当前 AKShare 接口不再支持 page 参数，单次返回最多 100 条
        - 本方法保留 max_page 参数结构，以便接口升级后扩展

        :param symbol: 股票代码，如 '000001'。
        :return: 新闻字典列表，每项包含 AKShare 返回的所有字段。
        """
        df_list = []
        for page in range(1, self.max_page):
            try:
                df = ak.stock_news_em(symbol=symbol)
                df_list.append(df)
                # 当前接口不分页，获取一次即可退出
                # 若未来接口支持分页，此处可传入 page 参数
                break
            except KeyError:
                # 与原始代码行为一致：KeyError 时停止翻页
                print(f"{symbol}: KeyError at page {page}, stopping.")
                break
            except Exception as e:
                if self.skip_on_error:
                    print(f"{symbol}: fetch error at page {page}: {e}")
                    break
                raise
            finally:
                if self.request_interval > 0:
                    time.sleep(self.request_interval)

        if not df_list:
            return []

        try:
            news_df = pd.concat(df_list, ignore_index=True)
        except Exception:
            return []

        # 补全缺失列，避免下游 KeyError
        for col in _NEWS_COLUMNS:
            if col not in news_df.columns:
                news_df[col] = ""

        return news_df.to_dict(orient="records")

    def process_batched(self, samples: dict) -> dict:
        """
        批量处理：将每条股票记录展开为多条新闻记录（flat_map）。

        输入输出均为列存储格式（Dict[str, List]）。

        :param samples: 列存储样本字典，key 为字段名，value 为该字段的列表。
        :return: 展开后的列存储字典，记录条数为各股票新闻总数。
        """
        keys = list(samples.keys())
        n = len(samples[keys[0]]) if keys else 0

        # 确定透传字段（extra_fields 指定时只透传指定字段，否则透传全部）
        passthrough_keys = self.extra_fields if self.extra_fields is not None else keys

        # 输出缓冲（列存储），只初始化透传字段 + 新闻字段
        out: dict[str, list] = {k: [] for k in passthrough_keys}
        for col in _NEWS_COLUMNS:
            if col not in out:
                out[col] = []
        # text 字段单独维护（由 text_output_field 决定内容）
        out["text"] = []

        for i in range(n):
            row = {k: samples[k][i] for k in keys}
            symbol = str(row.get(self.symbol_key, "")).strip()

            if not symbol:
                continue

            news_list = self._fetch_news(symbol)

            for news in news_list:
                # 透传原始字段（不包含 text，text 由新闻内容决定）
                for k in passthrough_keys:
                    if k != "text":
                        out.setdefault(k, []).append(row.get(k, ""))

                # 写入新闻字段
                for col in _NEWS_COLUMNS:
                    out.setdefault(col, []).append(str(news.get(col, "")))

                # text 字段（框架主键）= text_output_field 对应的新闻内容
                out["text"].append(str(news.get(self.text_output_field, "")))

        return out
