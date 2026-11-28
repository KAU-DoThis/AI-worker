"""LLM 백엔드 테스트 공용: 새면 안 되는 요청 내용, 예외 위생 검사."""
SECRET = "명동칼국수 9000원"  # 예외·로그에 새면 안 되는 요청 내용
MESSAGES = [{"role": "user", "content": SECRET}]


def assert_clean(error: BaseException):
    """예외에 요청·응답 내용이 없고 원래 예외 사슬이 끊겼는가 (원칙 17)."""
    assert SECRET not in str(error) and SECRET not in repr(error)
    assert error.__cause__ is None
    assert error.__context__ is None or error.__suppress_context__
