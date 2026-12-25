"""AI-assisted Q04 offline acquisition tests. Write only inside pytest's tmp_path."""
from datetime import datetime
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import zipfile

import pandas as pd
import pytest

from scripts import fetch_returns as general, download_fama_french_data as french
from scripts.MVO import fetch_mvo_returns as mvo
from src.shared.universal_yahoo_fetcher import UniversalYahooFetcher
from src.performance.compute_returns_universal import compute_returns_universal


@pytest.fixture
def market():
    dates = pd.to_datetime(['2024-12-31', '2025-01-02', '2025-01-03', '2025-01-24'])
    dates.name = 'Date'
    return pd.DataFrame({'Close': [100., 110., 121., 150.],
                         'Adj Close': [98., 108., 121., 151.],
                         'Dividends': [0., 2., 0., 3.]}, index=dates)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for script in (general, mvo):
        monkeypatch.setattr(script, 'DATA_RAW', tmp_path)
        monkeypatch.setattr(script, 'FALLBACK_GLOB_PREFIX', tmp_path / 'fallback_cache')
    monkeypatch.setattr(mvo, 'UNIVERSES_DIR', tmp_path)
    monkeypatch.setattr(UniversalYahooFetcher, '_fetch_from_yahoo', offline)
    return tmp_path


def offline(*args, **kwargs):
    raise ConnectionError('Simulated provider outage')


@pytest.mark.parametrize('frequency, code', [('daily', 'D'), ('weekly', 'W'), ('monthly', 'M')])
@pytest.mark.parametrize('precomputed', [True, False])
def test_cache_matches_direct(workspace, monkeypatch, market, frequency, code, precomputed):
    fetcher = UniversalYahooFetcher(workspace)
    monkeypatch.setattr(fetcher, '_fetch_from_yahoo', lambda **kwargs: market)
    args = dict(tickers='AAA', frequency=frequency, start_date='2024-12-01' if code == 'M' else '2024-12-28',
                end_date='2025-02-01')
    direct = fetcher.fetch_yahoo_universal(**args)
    cached = direct if precomputed else fetcher.fetch_yahoo_universal(**dict(args, frequency='daily'))
    path = workspace / f"AAA_{frequency if precomputed else 'daily'}_cache.pkl"
    cached.to_pickle(path)
    monkeypatch.setattr(fetcher, '_fetch_from_yahoo', offline)
    fallback = fetcher.fetch_yahoo_universal(**args)
    assert fallback.attrs['coverage']['source'] == 'cache'
    assert 'Adj_Close' in fallback.Data_Type.values
    pd.testing.assert_frame_equal(direct, fallback, check_freq=False)
    for kind in ('basic', 'total_return'):
        left = compute_returns_universal(direct, return_type=kind, freq=code)
        right = compute_returns_universal(fallback, return_type=kind, freq=code)
        pd.testing.assert_frame_equal(left[0], right[0])
        pd.testing.assert_series_equal(left[1], right[1])


def test_partial_window_uses_only_requested_daily_rows(workspace, monkeypatch, market):
    fetcher = UniversalYahooFetcher(workspace)
    monkeypatch.setattr(fetcher, '_fetch_from_yahoo', lambda **kwargs: market)
    for freq in ('daily', 'monthly'):
        fetcher.fetch_yahoo_universal('AAA', frequency=freq).to_pickle(workspace / f'AAA_{freq}_cache.pkl')
    args = dict(tickers='AAA', frequency='monthly', start_date='2024-12-01', end_date='2025-01-04')
    direct = fetcher.fetch_yahoo_universal(**args)
    monkeypatch.setattr(fetcher, '_fetch_from_yahoo', offline)
    cached = fetcher.fetch_yahoo_universal(**args)
    pd.testing.assert_frame_equal(direct, cached)
    result, div = compute_returns_universal(cached, freq='M')
    assert result.Return.iloc[-1] == pytest.approx(.234694)
    assert div.iloc[-1] == 2
    assert pd.read_pickle(workspace / 'AAA_monthly_cache.pkl').Value.max() == 151


def test_no_unsafe_fallback(workspace):
    fetcher = UniversalYahooFetcher(workspace)
    with pytest.raises(NotImplementedError):
        fetcher.fetch_yahoo_universal('AAA', save_fallback=True)
    with pytest.raises(ValueError):
        fetcher.fetch_yahoo_universal('AAA', start_date='2025-01-03', end_date='2025-01-02')
    with pytest.raises(ValueError, match='no fallback'):
        fetcher.fetch_yahoo_universal('AAA')
    assert not list(workspace.glob('*.pkl'))


@pytest.mark.parametrize('sector', [False, True])
def test_failed_second_fetch_cannot_reuse_first(workspace, monkeypatch, market, sector):
    good = workspace / 'first.txt'
    bad = workspace / 'second.txt'
    if sector:
        good.write_text('AAA\n')
        bad.write_text('BBB\n')
        resolved = {'us_equities': {'XLK': str(good), 'XLE': str(bad)}}
    else:
        good.write_text('{"tickers":["AAA"]}')
        bad.write_text('{"tickers":["BBB"]}')
        resolved = {'etf': {'ticker_json_file': str(good)}, 'crypto': {'ticker_json_file': str(bad)}}
    calls = []

    def request(self, tickers, **kwargs):
        calls.append(tickers)
        return market if tickers == ['AAA'] else offline()

    monkeypatch.setattr(UniversalYahooFetcher, '_fetch_from_yahoo', request)
    monkeypatch.setattr(general, 'resolve_asset_class_to_tickers', lambda *args: resolved)
    monkeypatch.setattr(sys, 'argv', ['fetch', '--asset-class', *resolved, '--write-provenance',
                                     '--date', '20250131', '--output-root', 'out'])
    general.main()
    assert calls == [['AAA'], ['BBB']]
    files = list(Path('out').rglob('*.pkl'))
    assert len(files) == 3
    assert all(('XLK' if sector else 'etf') in p.parts for p in files)
    provenance = json.loads(Path('out/provenance_20250131.json').read_text())
    assert len(provenance['generated_files']) == 3
    assert provenance['coverage'][0]['available'] == ['AAA']


@pytest.mark.parametrize('script', [general, mvo])
def test_dated_cache_and_partial_coverage(workspace, market, monkeypatch, script):
    (workspace / 'fallback_cache_20250101').mkdir()
    cache = workspace / 'fallback_cache_20250201'
    fetcher = UniversalYahooFetcher(cache)
    daily = fetcher._process_yahoo_data(market, ['AAA'], 'daily', ['close', 'adj_close', 'dividends'])
    daily.to_pickle(cache / 'AAA_daily_cache.pkl')
    path = workspace / 'example.json'
    path.write_text('{"tickers":["AAA","BBB"]}')
    if script is general:
        monkeypatch.setattr(general, 'resolve_asset_class_to_tickers',
                            lambda *args: {'etf': {'ticker_json_file': str(path)}})
        args = ['--asset-class', 'etf', '--write-provenance', '--output-root', 'out']
    else:
        args = ['--universe-id', 'example', '--output-dir', 'out']
    monkeypatch.setattr(sys, 'argv', ['fetch', *args, '--frequency', 'daily', 'weekly', 'monthly'])
    with pytest.warns(UserWarning, match='BBB'):
        script.main()
    assert len(list(Path('out').rglob('*.pkl'))) == 9
    for file in Path('out').rglob('*.pkl'):
        frame = pd.read_pickle(file)
        coverage = frame.attrs['coverage']
        assert coverage['omitted'] == ['BBB'] and coverage['available'] == ['AAA']
        assert coverage['requested'] == ['AAA', 'BBB']
        assert coverage['fallback_folder'] == cache.name
    if script is mvo:
        report = json.loads(Path('out/example_daily_dropped_tickers.json').read_text())
        assert datetime.fromisoformat(report['timestamp']).tzinfo is not None


@pytest.mark.parametrize('flag', ['--workers', '--retries', '--force', '--tickers', '--missing-dir', '--missing-file'])
def test_unsupported_options(monkeypatch, flag):
    args = [] if flag == '--force' else ['1']
    monkeypatch.setattr(sys, 'argv', ['fetch', '--asset-class', 'etf', flag, *args])
    with pytest.raises(SystemExit) as exc:
        general.parse_args()
    assert exc.value.code == 2


@pytest.mark.parametrize('freq, date, expected', [('daily', '20240228', '2024-02-28'),
                                               ('monthly', '202402', '2024-02-29')])
def test_factor_dates_and_units(monkeypatch, freq, date, expected):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w') as archive:
        archive.writestr('sample.csv', f'Notes\n,Mkt-RF,SMB,HML,RMW,CMA,RF\n{date},1,-2,3,4,5,0.1\nEnd\n')
    monkeypatch.setattr(french.requests, 'get', lambda url: SimpleNamespace(content=buf.getvalue()))
    result = french.fetch_and_parse_french('mock', freq)
    assert result.index.tolist() == [pd.Timestamp(expected)]
    assert result.iloc[0].tolist() == pytest.approx([.01, -.02, .03, .04, .05, .001])


@pytest.mark.parametrize('script', [general, mvo])
def test_dry_run_has_no_side_effects(workspace, monkeypatch, script):
    path = workspace / 'example.json'
    path.write_text('{"tickers":["AAA"]}')
    if script is general:
        monkeypatch.setattr(general, 'resolve_asset_class_to_tickers',
                            lambda *args: {'etf': {'ticker_json_file': str(path)}})
        args = ['--asset-class', 'etf', '--write-provenance', '--output-root', 'out']
    else:
        args = ['--universe-id', 'example', '--output-dir', 'out']
    monkeypatch.setattr(sys, 'argv', ['fetch', *args, '--dry-run'])
    monkeypatch.setattr(script, 'UniversalYahooFetcher', lambda *a: pytest.fail('unexpected fetcher'))
    script.main()
    assert list(workspace.iterdir()) == [path]


def test_complete_period_cache_cannot_disclose_partial_window(workspace, market):
    fetcher = UniversalYahooFetcher(workspace)
    daily = fetcher._process_yahoo_data(market, ['AAA'], 'daily', ['close', 'adj_close', 'dividends'])
    monthly = fetcher._resample_to_frequency(daily, 'monthly')
    monthly.to_pickle(workspace / 'AAA_monthly_cache.pkl')
    with pytest.warns(UserWarning, match='complete cached periods'):
        result = fetcher._load_fallback_cache(['AAA'], 'monthly', '2024-12-10', '2025-02-01')
    assert result.index.unique().tolist() == [pd.Timestamp('2025-01-31')]
    assert fetcher._load_fallback_cache(['AAA'], 'monthly', '2025-01-01', '2025-01-04') is None
    with pytest.raises(ValueError):
        fetcher.resample_cached_data('AAA', 'monthly', 'daily')


def test_multi_ticker_yahoo_fields_and_missing_prices(workspace, monkeypatch, market):
    fetcher = UniversalYahooFetcher(workspace)
    second = market.copy()
    second.iloc[1, :2] = float('nan')
    raw = pd.concat({'AAA': market, 'BBB': second}, axis=1)
    monkeypatch.setattr(fetcher, '_fetch_from_yahoo', lambda **kwargs: raw)
    data = fetcher.fetch_yahoo_universal(['AAA', 'BBB'], frequency='daily')
    result, _ = compute_returns_universal(data, freq='D')
    assert result.BBB.isna().tolist() == [False, True, True, False]
    assert result.AAA.notna().all()
    assert result.attrs['coverage']['omitted'] == []


def test_direct_and_fallback_paths_for_adjusted_only_cache(workspace, monkeypatch, market):
    fetcher = UniversalYahooFetcher(workspace)
    monkeypatch.setattr(fetcher, '_fetch_from_yahoo', lambda **kwargs: market)
    daily = fetcher.fetch_yahoo_universal('AAA', frequency='daily', data_types=['adj_close'])
    daily.to_pickle(workspace / 'AAA_daily_cache.pkl')
    monkeypatch.setattr(fetcher, '_fetch_from_yahoo', offline)
    result = fetcher.fetch_yahoo_universal('AAA', start_date='2024-12-01', frequency='monthly')
    assert set(result.Data_Type) == {'Adj_Close'}
    assert (workspace / 'AAA_monthly_cache.pkl').is_file()


def test_yahoo_request_and_adjusted_prices(tmp_path, monkeypatch, market):
    workspace = tmp_path
    def download(tickers, **options):
        assert tickers == ['AAA']
        assert options['interval'] == '1d'
        assert options['auto_adjust'] is False and options['actions'] is True
        assert options['end'] == '2025-01-04'
        return market

    monkeypatch.setattr('yfinance.download', download)
    fetcher = UniversalYahooFetcher(workspace)
    result = fetcher.fetch_yahoo_universal('AAA', frequency='daily', end_date='2025-01-04',
                                           use_fallback=False)
    assert result.index.max() == pd.Timestamp('2025-01-03')
    assert result.attrs['coverage']['source'] == 'yahoo'
    assert result.loc[result.Data_Type == 'Dividends', 'Value'].tolist() == [2.]
    assert not list(workspace.glob('*.pkl'))


@pytest.mark.parametrize('frequency, code, first', [
    ('weekly', 'W', '2025-01-24'),
    ('monthly', 'M', '2024-12-31'),
])
def test_missing_terminal_quote_survives_cache_resampling(workspace, monkeypatch, frequency, code, first):
    fetcher = UniversalYahooFetcher(workspace)
    dates = pd.DatetimeIndex([first, '2025-01-30', '2025-01-31'], name='Date')
    raw = pd.DataFrame({'Close': [100., 110., float('nan')]}, index=dates)
    monkeypatch.setattr(fetcher, '_fetch_from_yahoo', lambda **kwargs: raw)
    daily = fetcher.fetch_yahoo_universal('AAA', frequency='daily')
    daily.to_pickle(workspace / 'AAA_daily_cache.pkl')
    direct = fetcher.fetch_yahoo_universal('AAA', frequency=frequency)
    monkeypatch.setattr(fetcher, '_fetch_from_yahoo', offline)
    cached = fetcher.fetch_yahoo_universal('AAA', frequency=frequency)

    pd.testing.assert_frame_equal(cached, direct, check_freq=False)
    for observations in (direct, cached):
        returns, _ = compute_returns_universal(observations, freq=code, return_type='basic')
        assert returns.index.tolist() == [dates[0], dates[-1]]
        assert returns.Return.iloc[0] == 0
        assert pd.isna(returns.Return.iloc[-1])
