from unittest.mock import Mock, patch

from argon2 import PasswordHasher
import pytest
from streamlit.testing.v1 import AppTest

import authentication
from authentication import (
    INVALID_CREDENTIALS, PASSWORD_HASHER, UNAVAILABLE,
    LoginGuard, LoginThrottled, authenticate,
)


def account(password="senha atual ç 001"):
    store = Mock()
    store.read_login_credentials.return_value = ("usuário", password)
    return store


def test_existing_credentials_migrate_without_changing_password():
    store = account()
    assert authenticate(store, "usuário", "senha atual ç 001")
    username, old_password, encoded = store.replace_login_password.call_args.args
    assert username == "usuário"
    assert old_password == "senha atual ç 001"
    assert encoded.startswith("$argon2id$")
    assert PASSWORD_HASHER.verify(encoded, old_password)
    assert old_password not in encoded


@pytest.mark.parametrize("username,password", [
    ("outro", "senha atual ç 001"), ("usuário", "incorreta"),
    ("usuário", "senha atual ç 001 "), ("", "senha atual ç 001"), ("usuário", ""),
])
def test_incorrect_or_empty_credentials_never_migrate(username, password):
    store = account()
    assert not authenticate(store, username, password)
    store.replace_login_password.assert_not_called()


def test_hash_verification_does_not_accept_the_hash_as_a_password():
    encoded = PASSWORD_HASHER.hash("senha atual ç 001")
    store = account(encoded)
    assert authenticate(store, "usuário", "senha atual ç 001")
    assert not authenticate(store, "usuário", "errada")
    assert not authenticate(store, "usuário", encoded)
    assert not authenticate(store, "outro", "senha atual ç 001")
    store.replace_login_password.assert_not_called()


def test_outdated_hash_is_upgraded_after_successful_verification():
    old_hash = PasswordHasher(time_cost=1, memory_cost=1024, parallelism=1).hash("senha")
    store = account(old_hash)
    assert authenticate(store, "usuário", "senha")
    new_hash = store.replace_login_password.call_args.args[2]
    assert PASSWORD_HASHER.verify(new_hash, "senha")
    assert not PASSWORD_HASHER.check_needs_rehash(new_hash)


def test_malformed_hash_never_falls_back_to_plaintext():
    store = account("$argon2id$invalid")
    with pytest.raises(ValueError):
        authenticate(store, "usuário", "$argon2id$invalid")
    store.replace_login_password.assert_not_called()


def test_failed_migration_does_not_grant_access():
    store = account()
    store.replace_login_password.side_effect = OSError("provider failure")
    with pytest.raises(OSError):
        authenticate(store, "usuário", "senha atual ç 001")


def test_rate_limit_cannot_be_bypassed_by_changing_username_and_expires():
    guard = LoginGuard()
    store = account(PASSWORD_HASHER.hash("senha"))
    factory = Mock(return_value=store)
    with patch.object(authentication, "monotonic", return_value=10):
        for i in range(5):
            assert not guard.authenticate(factory, f"outro{i}", "errada")
        with pytest.raises(LoginThrottled):
            guard.authenticate(factory, "usuário", "senha")
    assert factory.call_count == 5
    with patch.object(authentication, "monotonic", return_value=70):
        assert guard.authenticate(factory, "usuário", "senha")


@pytest.fixture
def login_app(tmp_path):
    authentication._login_guard.clear()
    script = '''
import streamlit as st
from authentication import render_authentication

class FakeStore:
    def __init__(self):
        st.session_state['provider_calls'] = st.session_state.get('provider_calls', 0) + 1
    def read_login_credentials(self):
        if st.session_state.get('provider_failure'):
            raise RuntimeError('sensitive provider details')
        return 'usuário', st.session_state.get('stored_password', 'senha atual ç 001')
    def replace_login_password(self, username, previous, encoded):
        if st.session_state.get('migration_failure'):
            raise RuntimeError('sensitive migration details')
        st.session_state['stored_password'] = encoded

if render_authentication(FakeStore):
    st.session_state['private_result'] = 'portfolio'
    st.write('Conteúdo protegido')
else:
    st.write('Página pública')
'''
    script_path = tmp_path / 'login_app.py'
    script_path.write_text(script, encoding='utf-8')
    yield AppTest.from_file(str(script_path), default_timeout=15).run()
    authentication._login_guard.clear()


def submit(app, username="usuário", password="senha atual ç 001"):
    app.text_input(key="auth_username").set_value(username)
    app.text_input(key="auth_password").set_value(password)
    return app.button[0].click().run()


def test_first_submit_authenticates_and_logout_clears_private_state(login_app):
    app = login_app
    assert not app.exception
    assert not app.session_state['loggedIn']
    assert 'provider_calls' not in app.session_state
    assert app.markdown[0].value == 'Página pública'
    submit(app)
    assert not app.exception
    assert app.session_state['loggedIn']
    assert app.session_state['authenticated_user'] == 'usuário'
    assert app.session_state['stored_password'].startswith('$argon2id$')
    assert app.session_state.filtered_state.get('auth_password', '') == ''
    assert not app.error
    assert app.markdown[0].value == 'Conteúdo protegido'
    app.run()
    assert app.session_state['loggedIn']
    assert app.session_state['provider_calls'] == 1
    app.button(key='logout').click().run()
    assert not app.exception
    assert not app.session_state['loggedIn']
    assert 'private_result' not in app.session_state
    assert 'authenticated_user' not in app.session_state
    assert app.markdown[0].value == 'Página pública'
    assert app.text_input(key='auth_password').value == ''


def test_incorrect_then_correct_submit_uses_current_form_values(login_app):
    app = submit(login_app, password="errada")
    assert not app.exception
    assert not app.session_state['loggedIn']
    assert app.error[0].value == INVALID_CREDENTIALS
    assert app.text_input(key='auth_password').value == ''
    assert 'stored_password' not in app.session_state
    submit(app)
    assert not app.exception
    assert app.session_state['loggedIn']
    assert not app.error


def test_legacy_session_requires_login_after_upgrade(login_app):
    login_app.session_state['loggedIn'] = True
    app = login_app.run()
    assert not app.exception
    assert not app.session_state['loggedIn']
    assert 'private_result' not in app.session_state
    assert app.markdown[0].value == 'Página pública'
    assert 'provider_calls' not in app.session_state


@pytest.mark.parametrize('failure', ['provider_failure', 'migration_failure'])
def test_provider_errors_keep_content_protected_and_hide_details(login_app, failure):
    login_app.session_state[failure] = True
    app = submit(login_app)
    assert not app.exception
    assert not app.session_state['loggedIn']
    assert 'authenticated_user' not in app.session_state
    assert 'private_result' not in app.session_state
    assert app.error[0].value == UNAVAILABLE
    assert app.text_input(key='auth_password').value == ''


def test_new_sessions_share_rate_limit(login_app):
    app = login_app
    for _ in range(5):
        submit(app, password='errada')
    other = AppTest.from_file(app._script_path, default_timeout=15).run()
    submit(other)
    assert not other.exception
    assert not other.session_state['loggedIn']
    assert 'Muitas tentativas' in other.error[0].value
    assert 'provider_calls' not in other.session_state


def google_store():
    from plangoogle import PlanGoogle
    google = PlanGoogle.__new__(PlanGoogle)
    google.spreadsheetname = 'Position_Control'
    google.client = Mock()
    worksheet = google.client.open.return_value.worksheet.return_value
    worksheet.get_all_values.return_value = [['Login', 'Senha'], ['00123', '000456']]
    return google, worksheet


def test_google_credentials_preserve_leading_zeroes():
    google, worksheet = google_store()
    assert google.read_login_credentials() == ('00123', '000456')
    google.client.open.assert_called_once_with('Position_Control')
    google.client.open.return_value.worksheet.assert_called_once_with('Login')
    worksheet.get_all_records.assert_not_called()


def test_google_migration_only_updates_password_cell_without_rendering():
    google, worksheet = google_store()
    with patch('plangoogle.st') as ui, patch('plangoogle.Spread') as spread:
        google.replace_login_password('00123', '000456', '$argon2id$new')
    worksheet.update_cell.assert_called_once_with(2, 2, '$argon2id$new')
    assert not ui.mock_calls
    spread.assert_not_called()


def test_google_migration_rejects_credentials_changed_since_read():
    google, worksheet = google_store()
    with pytest.raises(ValueError):
        google.replace_login_password('00123', 'old-password', '$argon2id$new')
    worksheet.update_cell.assert_not_called()


@pytest.mark.parametrize('rows', [[], [['Login', 'Senha']], [['Login', 'Senha'], ['user']],
                                  [['Login', 'Senha'], ['', 'senha']],
                                  [['Login', 'Senha'], ['user', '']]])
def test_google_invalid_credentials_fail_closed(rows):
    google, worksheet = google_store()
    worksheet.get_all_values.return_value = rows
    with pytest.raises(ValueError):
        google.read_login_credentials()
