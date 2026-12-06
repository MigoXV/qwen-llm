import json
import pytest
from fastapi.testclient import TestClient
from openai import OpenAI
from pydantic import BaseModel
from qwen_llm.servicer.app import create_app
from tests.test_responses import FakeEngine, payload, parse_sse

SCHEMA = {"type": "object", "properties": {"text": {"type": "string"}},
          "required": ["text"], "additionalProperties": False}
FORMAT = {"type": "json_schema", "name": "MeetingProduct", "schema": SCHEMA, "strict": True}


class StructuredEngine(FakeEngine):
    async def prepare(self, messages, effort):
        instruction_positions = [i for i, msg in enumerate(messages) if msg['role'] in ('system', 'developer')]
        assert instruction_positions in ([], [0])
        if instruction_positions:
            assert messages[0]['role'] == 'system'
        return await super().prepare(messages, effort)

    async def generate(self, prompt, request_id, **kwargs):
        self.sampling = kwargs
        async for item in super().generate(prompt, request_id, **kwargs):
            yield item


class Product(BaseModel):
    text: str


@pytest.mark.parametrize('request_input,instructions,expected_prefix,history', [
    ([{'role': 'developer', 'content': '开发者要求'}, {'role': 'user', 'content': '你好'}],
     None, '开发者要求', [{'role': 'user', 'content': '你好'}]),
    ('你好', '顶层指令', '顶层指令', [{'role': 'user', 'content': '你好'}]),
    ([{'role': 'system', 'content': [{'type': 'input_text', 'text': '系统要求'}]},
      {'role': 'developer', 'content': '开发者要求'},
      {'role': 'user', 'content': '你好'}, {'role': 'assistant', 'content': '您好'},
      {'role': 'user', 'content': '继续'}],
     '顶层指令', '顶层指令\n\n系统要求\n\n开发者要求',
     [{'role': 'user', 'content': '你好'}, {'role': 'assistant', 'content': '您好'},
      {'role': 'user', 'content': '继续'}]),
])
def test_responses_sdk_parse_merges_leading_instructions(request_input, instructions, expected_prefix, history):
    engine = StructuredEngine(['{"text":"纪要"}'])
    with TestClient(create_app(engine=engine)) as http, OpenAI(
        api_key='local-test', base_url='http://testserver/v1', http_client=http, max_retries=0,
        _strict_response_validation=True,
    ) as client:
        response = client.responses.parse(model='qwen3-14b', input=request_input, instructions=instructions,
                                          text_format=Product, store=False)

    assert response.status == 'completed'
    assert response.output_parsed == Product(text='纪要')
    assert response.text.format.strict is True
    messages = engine.prepared[0][0]
    prefix, schema = messages[0]['content'].split('\n\nReturn JSON matching this schema and its field descriptions:\n')
    assert prefix == expected_prefix
    assert json.loads(schema) == engine.sampling['json_schema'] == response.text.format.schema_
    assert messages[1:] == history


def test_chat_sdk_parse_merges_leading_instructions():
    engine = StructuredEngine(['{"text":"纪要"}'])
    messages = [{'role': 'system', 'content': '系统要求'},
                {'role': 'developer', 'content': [{'type': 'text', 'text': '开发者要求'}]},
                {'role': 'user', 'content': '你好'}]
    with TestClient(create_app(engine=engine)) as http, OpenAI(
        api_key='local-test', base_url='http://testserver/v1', http_client=http, max_retries=0,
        _strict_response_validation=True,
    ) as client:
        reply = client.chat.completions.parse(model='qwen3-14b', messages=messages, response_format=Product)

    assert reply.choices[0].message.parsed == Product(text='纪要')
    prepared = engine.prepared[0][0]
    prefix, schema = prepared[0]['content'].split('\n\nReturn JSON matching this schema and its field descriptions:\n')
    assert prefix == '系统要求\n\n开发者要求'
    assert json.loads(schema) == engine.sampling['json_schema']
    assert prepared[1:] == messages[2:]


@pytest.mark.parametrize('path,field,structured', [
    ('/v1/responses', 'input', {'text': {'format': FORMAT}}),
    ('/v1/chat/completions', 'messages', {'response_format': {
        'type': 'json_schema', 'json_schema': {k: v for k, v in FORMAT.items() if k != 'type'},
    }}),
])
@pytest.mark.parametrize('role', ['system', 'developer'])
def test_late_instruction_is_rejected_before_engine(path, field, structured, role):
    engine = StructuredEngine(['{"text":"纪要"}'])
    with TestClient(create_app(engine=engine)) as client:
        reply = client.post(path, json={'model': 'qwen3-14b', **structured, field: [
            {'role': 'user', 'content': '你好'}, {'role': role, 'content': '中途指令'},
        ]})
    assert reply.status_code == 400
    assert reply.json()['error']['code'] == 'invalid_request_error'
    assert 'system 和 developer 消息只能出现在对话开头' in reply.json()['error']['message']
    assert not engine.prepared


@pytest.mark.parametrize('stream', [False, True])
def test_meetnote_request_honors_schema_and_thinking_fields(stream):
    engine = StructuredEngine(['{"text":"纪要"}'])
    with TestClient(create_app(engine=engine)) as client:
        reply = client.post('/v1/responses', json=payload(
            stream=stream, enable_thinking=False, text={'format': FORMAT}))
        assert reply.status_code == 200
        result = parse_sse(reply.text)[-1]['response'] if stream else reply.json()
        assert result['status'] == 'completed'
        assert result['text']['format'] == FORMAT
        assert json.loads(result['output'][0]['content'][0]['text']) == {'text': '纪要'}
        assert engine.sampling['json_schema'] == SCHEMA
        assert engine.prepared[0][1] == 'none'
        assert json.dumps(SCHEMA, ensure_ascii=False, separators=(',', ':')) in engine.prepared[0][0][0]['content']
        assert engine.prepared[0][0][-1] == {'role':'user','content':'你好'}


@pytest.mark.parametrize('extra', [
    {'enable_thinking': False, 'reasoning': {'effort': 'high'}},
    {'enable_thinking': False, 'chat_template_kwargs': {'enable_thinking': True}},
    {'enable_thinking': 'false'},
    {'enable_thinking': True, 'text': {'format': FORMAT}},
    {'text': {'format': {**FORMAT, 'schema': {'type': 'invalid'}}}},
])
def test_invalid_format_or_conflicting_flags_rejected_before_engine(extra):
    engine = StructuredEngine()
    with TestClient(create_app(engine=engine)) as client:
        assert client.post('/responses', json=payload(**extra)).status_code == 400
        assert not engine.prepared


def test_invalid_structured_completion_does_not_disable_engine():
    engine = StructuredEngine(['{"text":42}'])
    with TestClient(create_app(engine=engine)) as client:
        result = client.post('/responses', json=payload(text={'format': FORMAT}))
        assert result.status_code == 500
        assert result.json()['error']['code'] == 'structured_output_invalid'
        assert client.get('/health/ready').status_code == 200
        assert 'responses_inflight 0.0' in client.get('/metrics').text
        engine.chunks = ['{"text":"恢复"}']
        assert client.post('/responses', json=payload(text={'format': FORMAT})).json()['status'] == 'completed'


def test_legacy_thinking_flag_and_json_object_remain_supported():
    engine = StructuredEngine(['{"text":"ok"}'])
    with TestClient(create_app(engine=engine)) as client:
        result = client.post('/responses', json=payload(
            chat_template_kwargs={'enable_thinking': False}, text={'format': {'type': 'json_object'}}))
        assert result.json()['status'] == 'completed'
        assert engine.sampling['json_object'] is True
