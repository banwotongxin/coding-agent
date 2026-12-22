"""同步 OpenAI Chat Completions 客户端。"""

import http.client as http
import json
import os
from concurrent.futures import CancelledError
from threading import Event
from time import monotonic
from urllib.parse import urlsplit


def _chunks(response, check):
    if response.headers.get_content_type() != 'text/event-stream':
        raw = response.read(16 * 1024 * 1024 + 1)
        check()
        if len(raw) > 16 * 1024 * 1024:
            raise RuntimeError('模型 JSON 响应过大')
        yield json.loads(raw)
        return

    data = []
    while True:
        raw = response.readline(1024 * 1024 + 1)
        check()
        if len(raw) > 1024 * 1024:
            raise RuntimeError('模型 SSE 行过长')
        line = raw.decode('utf-8').rstrip('\r\n')
        if line.startswith('data:'):
            data.append(line[5:].lstrip(' '))
        if not line and data:
            payload = '\n'.join(data).strip()
            data.clear()
            if payload == '[DONE]':
                return
            if payload:
                yield json.loads(payload)
        if not raw:
            raise RuntimeError('模型 SSE 流意外中断，未收到 [DONE]')


def _message(chunks, emit):
    parts, calls = [], {}
    for chunk in chunks:
        if chunk.get('error'):
            raise RuntimeError('模型服务返回 error，未能完成请求')
        choices = chunk.get('choices') or []
        if choices:
            choice = choices[0]
            delta = choice.get('delta') or choice.get('message') or {}
            text = delta.get('content')
            if text:
                if not isinstance(text, str):
                    raise RuntimeError('模型 content 不是字符串')
                parts.append(text)
                emit('message.delta', text=text)
            for pos, fragment in enumerate(delta.get('tool_calls') or []):
                index = fragment.get('index', pos)
                call = calls.setdefault(index, {
                    'id': '', 'type': 'function',
                    'function': {'name': '', 'arguments': ''},
                })
                call['id'] += fragment.get('id') or ''
                function = fragment.get('function') or {}
                for field in ('name', 'arguments'):
                    call['function'][field] += function.get(field) or ''
        tokens = (chunk.get('usage') or {}).get('total_tokens')
        if type(tokens) is int:
            emit('usage', tokens=tokens)

    if not parts and not calls:
        raise RuntimeError('模型未返回文本或工具调用')
    message = {'role': 'assistant', 'content': ''.join(parts) or None}
    if calls:
        if any(not c['id'] or not c['function']['name'] for c in calls.values()):
            raise RuntimeError('模型工具调用缺少 id 或函数名')
        message['tool_calls'] = [calls[i] for i in sorted(calls)]
    return message


class Model:
    def __init__(self):
        self.api_key = os.getenv('OPENAI_API_KEY', '').strip()
        self.base_url = os.getenv('OPENAI_BASE_URL') or os.getenv('LLM_BASE_URL') or 'https://api.openai.com/v1'
        self.model = os.getenv('OPENAI_MODEL') or os.getenv('LLM_MODEL') or 'gpt-4.1-mini'

    def chat(self, messages, tools, emit, cancel: Event) -> dict:
        deadline = monotonic() + 180

        def check():
            if cancel.is_set():
                raise CancelledError('模型请求已取消')
            if monotonic() >= deadline:
                raise TimeoutError('模型请求超过 180 秒')

        check()
        url = urlsplit(self.base_url)
        if (url.scheme not in ('http', 'https') or not url.hostname
                or url.username is not None or url.query or url.fragment):
            raise ValueError('OPENAI_BASE_URL 必须是无凭据、查询参数和片段的 HTTP(S) 地址')
        local = url.hostname in ('localhost', '127.0.0.1', '::1')
        if not local and not self.api_key:
            raise ValueError('非本地模型需要设置 OPENAI_API_KEY')
        if not local and url.scheme != 'https':
            raise ValueError('非本地模型必须使用 HTTPS')
        headers = {'Content-Type': 'application/json',
                   'Accept': 'text/event-stream, application/json'}
        if self.api_key:
            if not self.api_key.isascii() or not self.api_key.isprintable():
                raise ValueError('OPENAI_API_KEY 含非法字符')
            headers['Authorization'] = 'Bearer ' + self.api_key
        body = {'model': self.model, 'messages': messages, 'stream': True,
                'stream_options': {'include_usage': True}}
        if tools:
            body['tools'] = tools
        path = url.path.rstrip('/') + '/chat/completions'
        connection = http.HTTPSConnection if url.scheme == 'https' else http.HTTPConnection
        conn = connection(url.hostname, url.port, timeout=30)
        try:
            conn.request('POST', path, json.dumps(body).encode(), headers)
            with conn.getresponse() as response:
                check()
                if 300 <= response.status < 400:
                    raise RuntimeError(f'拒绝模型服务重定向 HTTP {response.status}')
                if not 200 <= response.status < 300:
                    reason = http.responses.get(response.status, '请求失败')
                    raise RuntimeError(f'模型服务 HTTP {response.status}: {reason}')
                message = _message(_chunks(response, check), emit)
                check()
                return message
        except TimeoutError:
            check()
            raise TimeoutError('模型连接或读取超时（30 秒）') from None
        except (OSError, http.HTTPException) as exc:
            check()
            raise RuntimeError(f'模型网络请求失败：{type(exc).__name__}') from None
        except (json.JSONDecodeError, UnicodeDecodeError, TypeError, AttributeError, KeyError):
            raise RuntimeError('模型返回的 JSON 或消息结构无效') from None
        finally:
            conn.close()
