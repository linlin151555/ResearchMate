from dataclasses import asdict
from hashlib import sha256
from urllib.parse import urlsplit

from langchain.tools import tool
from requests import PreparedRequest, RequestException, Response, Session
from requests.adapters import HTTPAdapter
from requests.exceptions import ProxyError, Timeout
from requests.utils import select_proxy
from tavily import TavilyClient
from tavily.errors import (
    BadRequestError,
    ForbiddenError,
    InvalidAPIKeyError,
    TimeoutError as TavilyTimeoutError,
    UsageLimitExceededError,
)

from .config import Settings
from .evidence import Evidence


class WebSearchError(RuntimeError):
    """联网搜索无法完成。"""

    def __init__(self, message: str, *, retryable: bool = True):
        super().__init__(message)
        self.retryable = retryable


class _TavilyProxyFallbackAdapter(HTTPAdapter):
    def __init__(self) -> None:
        super().__init__()
        self._retried_directly = False

    def send(self, request: PreparedRequest, **kwargs) -> Response:
        try:
            return super().send(request, **kwargs)
        except (ProxyError, Timeout):
            if self._retried_directly or not select_proxy(request.url, kwargs.get("proxies")):
                raise

        # Bypass the proxy for this request while preserving its TLS and timeout settings.
        self._retried_directly = True
        kwargs["proxies"] = {}
        try:
            return super().send(request, **kwargs)
        except Timeout:
            raise WebSearchError("Tavily 通过代理请求失败，绕过代理重试后仍然超时。") from None
        except RequestException:
            raise WebSearchError("Tavily 通过代理请求失败，绕过代理重试后仍无法获取结果。") from None


def web_search(
    query: str,
    api_key: str | None,
    max_results: int = 5,
) -> list[Evidence]:
    """查询 Tavily，并将有效的网页结果转换为证据。"""
    query = query.strip()
    if not query:
        raise ValueError("请输入要联网搜索的问题。")
    if not 1 <= max_results <= 20:
        raise ValueError("网页搜索结果数必须在 1 到 20 之间。")
    api_key = (api_key or "").strip()
    if not api_key:
        raise WebSearchError("缺少 TAVILY_API_KEY，请在 .env 中配置。", retryable=False)

    try:
        with Session() as session:
            session.mount("https://api.tavily.com/", _TavilyProxyFallbackAdapter())
            client = TavilyClient(api_key=api_key, session=session)
            response = client.search(
                query=query,
                max_results=max_results,
                search_depth="basic",
                include_answer=False,
                include_raw_content=False,
                timeout=15,
            )
    except (InvalidAPIKeyError, ForbiddenError):
        raise WebSearchError("Tavily 鉴权失败，请检查 API Key 和账户权限。", retryable=False) from None
    except UsageLimitExceededError:
        raise WebSearchError("Tavily 搜索额度不足或请求过于频繁。", retryable=False) from None
    except TavilyTimeoutError:
        raise WebSearchError("Tavily 搜索超时，请稍后重试。") from None
    except BadRequestError:
        raise WebSearchError("Tavily 拒绝了请求，请调整搜索关键词后重试。") from None
    except RequestException:
        raise WebSearchError("无法获取 Tavily 搜索结果，请稍后重试。") from None

    rows = response.get("results") if isinstance(response, dict) else None
    if not isinstance(rows, list):
        raise WebSearchError("Tavily 返回了无法识别的搜索结果。")

    results: list[Evidence] = []
    seen_urls: set[str] = set()
    for result in rows:
        if not isinstance(result, dict):
            continue
        raw_url = result.get("url")
        raw_content = result.get("content")
        if not isinstance(raw_url, str) or not isinstance(raw_content, str):
            continue
        content = raw_content.strip()
        try:
            parsed_url = urlsplit(raw_url.strip())
            if parsed_url.scheme not in {"http", "https"} or not parsed_url.hostname:
                continue
            if parsed_url.username is not None:
                continue
        except ValueError:
            continue

        url = parsed_url._replace(fragment="").geturl()
        if not content or url in seen_urls:
            continue
        seen_urls.add(url)

        raw_title = result.get("title")
        title = raw_title.strip() if isinstance(raw_title, str) else ""
        url_hash = sha256(url.encode("utf-8")).hexdigest()
        results.append(
            Evidence(
                source_id=f"web_{url_hash}",
                kind="web",
                title=title or url,
                content=content,
                url=url,
            )
        )
    return results


def make_web_tool(settings: Settings):
    """创建可交给 LangChain Agent 的联网搜索工具。"""

    @tool("web_search", response_format="content_and_artifact")
    def search_web(query: str):
        """用适合公开检索的关键词搜索网页，返回标题、链接和摘录。"""
        try:
            evidence = web_search(query, api_key=settings.tavily_api_key)
        except WebSearchError as error:
            return str(error), {"evidence": [], "error": str(error), "retryable": error.retryable}
        except ValueError as error:
            return str(error), {"evidence": [], "error": str(error)}
        if not evidence:
            return "本次联网搜索没有找到可引用的网页结果。", {"evidence": []}

        content = "\n\n".join(
            f"[{item.source_id}]\n标题：{item.title}\n链接：{item.url}\n摘录：{item.content}"
            for item in evidence
        )
        return content, {"evidence": [asdict(item) for item in evidence]}

    return search_web
