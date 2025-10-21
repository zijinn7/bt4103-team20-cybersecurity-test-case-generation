import asyncio
import logging
from typing import Any, Callable, Coroutine, TypeVar

F = TypeVar("F", bound=Callable[..., Coroutine[Any, Any, Any]])
logger = logging.getLogger(__name__)


def async_retry(max_retries: int = 3, delay: float = 1.0) -> Callable[[F], F]:
    """
    Retry decorator for async functions.

    Retries the decorated async function up to `max_retries` times,
    waiting `delay` seconds between attempts.
    """
    def decorator(func: F) -> F:
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exception = None
            for attempt in range(1, max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    logger.warning(f"[async_retry] Attempt {attempt}/{max_retries} failed: {e}")
                    if attempt < max_retries:
                        await asyncio.sleep(delay)

            raise RuntimeError(f"Function '{func.__name__}' failed after {max_retries} retries") from last_exception

        return wrapper  # type: ignore

    return decorator
