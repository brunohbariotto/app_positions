from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import optimization_page
from models import Models
from oscillator_optimization import VERSION, allocation_history, merge_saved, Windows


def configuration():
    return pd.DataFrame([{'Ticker': 'A', 'slow_dias': 144, 'medium_dias': 48,
                           'fast_dias': 24, 'versao': VERSION, 'fim_historico': '2014-01-01'}])


def history():
    rng = np.random.default_rng(10)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(.0002, .02, 1500))),
                     index=pd.bdate_range('2010-01-01', periods=1500))


def test_allocation_uses_saved_windows_and_keeps_missing_tickers():
    p = history()
    model = Models()
    prices = pd.DataFrame({'A': p, 'B': p * 1.1})
    with patch('models.st'):
        original = model.oscilador(prices)
    with patch.object(optimization_page, 'maximum_history', return_value=p), \
            patch.object(optimization_page, 'st'), patch('models.st') as ui:
        result = optimization_page.allocation_with_saved_windows(
            model, prices, configuration())
    displayed = ui.write.call_args_list[-1].args[0]
    assert result.loc['A', 'pos_osc'] == allocation_history(p, Windows(144, 48, 24)).iloc[-1]
    assert result.loc['B', 'pos_osc'] == original.loc['B', 'pos_osc']
    pd.testing.assert_series_equal(displayed.iloc[-1], result.pos_osc, check_names=False)


@pytest.mark.parametrize('calendar', ['daily', 'business'])
def test_optimized_history_matches_every_signal_and_current_position(calendar):
    p = history()
    other = (p.iloc[:-2] * 1.1).rename('B')
    if calendar == 'daily':
        # Classes include weekends and dates after the latest completed quote.
        index = pd.date_range(p.index[-210], p.index[-1] + pd.Timedelta(days=2))
    else:
        # The basket may be missing the last quote available to optimization.
        index = p.index[-210:-1]
    prices = pd.DataFrame({'A': p, 'B': other, 'Taxa_Juros_Brasil': p / 10})
    prices = prices.reindex(index, method='ffill').ffill()
    config = pd.concat([configuration(), pd.DataFrame([{
        'Ticker': 'B', 'slow_dias': 192, 'medium_dias': 72, 'fast_dias': 18,
        'versao': VERSION, 'fim_historico': '2014-01-01',
    }])], ignore_index=True)
    model = Models()
    with patch('models.st') as legacy_ui:
        original = model.oscilador(prices)
    original_history = legacy_ui.write.call_args_list[-1].args[0]
    with patch.object(optimization_page, 'maximum_history', side_effect=[p, other]) as provider, \
            patch.object(optimization_page, 'st'), patch('models.st') as ui:
        result = optimization_page.allocation_with_saved_windows(model, prices, config)
    displayed = ui.write.call_args_list[-1].args[0]
    expected_index = index.union(p.index[p.index >= index.min()])
    pd.testing.assert_index_equal(displayed.index, expected_index)
    for ticker, source, windows in [('A', p, Windows(144, 48, 24)),
                                     ('B', other, Windows(192, 72, 18))]:
        expected = allocation_history(source, windows).reindex(expected_index, method='ffill')
        pd.testing.assert_series_equal(displayed[ticker], expected, check_names=False, check_freq=False)
        assert result.loc[ticker, 'pos_osc'] == expected.iloc[-1]
    pd.testing.assert_series_equal(
        displayed['Taxa_Juros_Brasil'],
        original_history['Taxa_Juros_Brasil'].reindex(expected_index, method='ffill'),
        check_freq=False,
    )
    assert result.loc['Taxa_Juros_Brasil', 'pos_osc'] == original.loc['Taxa_Juros_Brasil', 'pos_osc']
    assert provider.call_count == 2


def test_optimized_history_respects_selected_end_date_and_full_warmup():
    p = history()
    cutoff = p.index[-90]
    prices = p.loc[:cutoff].iloc[-20:].to_frame('A')
    with patch.object(optimization_page, 'maximum_history', return_value=p), \
            patch.object(optimization_page, 'st'), patch('models.st') as ui:
        result = optimization_page.allocation_with_saved_windows(
            Models(), prices, configuration(), as_of=cutoff)
    displayed = ui.write.call_args_list[-1].args[0]
    expected = allocation_history(p.loc[:cutoff], Windows(144, 48, 24)).loc[prices.index]
    pd.testing.assert_series_equal(displayed.A, expected, check_names=False)
    assert displayed.index.max() == cutoff
    assert result.loc['A', 'pos_osc'] == expected.iloc[-1]


def test_optimized_history_does_not_fill_before_first_valid_signal():
    p = history()
    with patch.object(optimization_page, 'maximum_history', return_value=p), \
            patch.object(optimization_page, 'st'), patch('models.st') as ui:
        optimization_page.allocation_with_saved_windows(Models(), p.to_frame('A'), configuration())
    displayed = ui.write.call_args_list[-1].args[0]
    assert displayed.A.iloc[:64].isna().all()
    assert displayed.A.iloc[64:].notna().all()


def test_allocation_page_history_matches_current_percentages_in_both_tabs():
    script = '''
import importlib.util
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import optimization_page
from models import Models
from oscillator_optimization import VERSION

spec = importlib.util.spec_from_file_location('allocation_test_pages', Path.cwd() / 'pages.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
rng = np.random.default_rng(10)
p = pd.Series(100 * np.exp(np.cumsum(rng.normal(.0002, .02, 1500))),
              index=pd.bdate_range('2010-01-01', periods=1500))
def download(tickers, *args):
    return pd.DataFrame({ticker: p.iloc[-210:] for ticker in tickers})
assets = pd.DataFrame({'Acao': ['^BVSP.SA', 'Taxa_Juros_Brasil'],
                       'pos_atual': [100., 100.], 'pos_markw': [100., 100.]})
positions = pd.DataFrame({'Acao': ['TEST.SA'], 'pos_atual': [100.]})
configuration = pd.DataFrame([
    {'Ticker': ticker, 'slow_dias': slow, 'medium_dias': 48, 'fast_dias': 24,
     'versao': VERSION, 'fim_historico': '2014-01-01'}
    for ticker, slow in [('^BVSP.SA', 144), ('TEST.SA', 192)]
])
with patch.object(Models, 'download_prices_novo', side_effect=download), \\
        patch.object(module.Pages, '_download_fred_series', return_value=(p / 10).to_frame('Taxa_Juros_Brasil')), \\
        patch.object(optimization_page, 'maximum_history', return_value=p):
    module.Pages().alocacao_por_ativo(assets, positions, 'M\\u00e1x', 8,
                                     p.index[0], p.index[-1], optimized_windows=configuration)
'''
    app = AppTest.from_string(script, default_timeout=30).run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == ['Classe de Ativos', 'Acoes IBOV']
    for tab, ticker, slow in [(app.tabs[0], '^BVSP.SA', 144), (app.tabs[1], 'TEST.SA', 192)]:
        frames = [element.value for element in tab.dataframe]
        current = next(frame for frame in frames if list(frame.columns) == ['Ticker', 'pos_osc'])
        expected = allocation_history(history(), Windows(slow, 48, 24)).iloc[-1]
        assert current.set_index('Ticker').loc[ticker, 'pos_osc'] == expected
        historical = next(frame for frame in frames
                          if ticker in frame.columns and frame[ticker].iloc[-1] == expected)
        assert historical[ticker].iloc[-1] == current.set_index('Ticker').loc[ticker, 'pos_osc']
        assert historical.index.min() == history().index[-210]


def test_provider_failure_keeps_original_allocation():
    legacy = Mock()
    original = pd.DataFrame({'pos_osc': [45.]}, index=['A'])
    legacy.oscilador.return_value = original
    with patch.object(optimization_page, 'maximum_history', side_effect=ValueError('offline')), \
            patch.object(optimization_page, 'st'):
        result = optimization_page.allocation_with_saved_windows(
            legacy, history().to_frame('A'), configuration())
    pd.testing.assert_frame_equal(result, original)


def test_historical_view_rejects_parameters_trained_in_its_future():
    legacy = Mock()
    original = pd.DataFrame({'pos_osc': [45.]}, index=['A'])
    legacy.oscilador.return_value = original
    with patch.object(optimization_page, 'maximum_history') as provider, \
            patch.object(optimization_page, 'st'):
        result = optimization_page.allocation_with_saved_windows(
            legacy, history().to_frame('A'), configuration(), as_of='2013-01-01')
    provider.assert_not_called()
    pd.testing.assert_frame_equal(result, original)


def test_maximum_history_requests_adjusted_full_history_without_padding():
    history_df = pd.DataFrame({'Adj Close': [100., 105., 106.]},
                              index=pd.to_datetime(['2020-01-02', '2020-01-03', '2020-01-06']))
    with patch.object(optimization_page.yf, 'Ticker') as ticker:
        ticker.return_value.history.return_value = history_df
        result = optimization_page.maximum_history.__wrapped__('^BVSP.SA')
    ticker.assert_called_once_with('^BVSP')
    args = ticker.return_value.history.call_args.kwargs
    assert args['period'] == 'max' and args['auto_adjust'] is False
    assert len(result) == 3


def test_page_run_review_and_save_without_external_writes():
    script = '''
import numpy as np
import pandas as pd
import streamlit as st
from unittest.mock import patch
import optimization_page
from oscillator_optimization import merge_saved
class FakeGoogle:
    def read_oscillator_windows(self):
        return st.session_state.get('fake_sheet', pd.DataFrame())
    def save_oscillator_windows(self, frame):
        st.session_state['fake_sheet'] = merge_saved(self.read_oscillator_windows(), frame)
rng = np.random.default_rng(10)
p = pd.Series(100 * np.exp(np.cumsum(rng.normal(.0002, .02, 1500))),
              index=pd.bdate_range('2010-01-01', periods=1500))
with patch.object(optimization_page, 'maximum_history', return_value=p):
    optimization_page.render_optimization_page(FakeGoogle(), ['A', 'B', 'Taxa_Juros_Brasil'])
'''
    app = AppTest.from_string(script, default_timeout=30).run()
    assert not app.exception
    assert app.multiselect[0].options == ['A', 'B']
    app.button[0].click().run()
    assert not app.exception
    assert 'A' in app.session_state['oscillator_results']
    save = next(button for button in app.button if button.label == 'Salvar janelas no Position_Control')
    save.click().run()
    assert not app.exception
    assert app.session_state['fake_sheet'].Ticker.tolist() == ['A']


def test_google_persistence_only_writes_configuration_sheet():
    import plangoogle
    google = plangoogle.PlanGoogle.__new__(plangoogle.PlanGoogle)
    google.spreadsheetname = 'Position_Control'
    google.client = Mock()
    google.read_oscillator_windows = Mock(return_value=pd.DataFrame())
    with patch.object(plangoogle, 'Spread') as spread:
        google.save_oscillator_windows(configuration())
    call = spread.return_value.df_to_sheet.call_args
    assert call.kwargs['sheet'] == 'Oscillator_Windows'
    assert call.kwargs['index'] is False
    assert call.args[0].Ticker.tolist() == ['A']
