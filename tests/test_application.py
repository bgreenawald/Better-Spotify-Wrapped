import os
from pathlib import Path

import pytest

from dashboard.application import create_app


@pytest.fixture(scope="session")
def setup_chrome_environment(tmp_path_factory) -> Path | None:
    """Set up a Chrome profile and ChromeDriver for the browser test.

    Requested only by the end-to-end test below. It used to be an autouse
    session fixture in conftest.py, so every unit test run -- pure pandas
    included -- paid for ChromeDriver resolution first.

    In CI there is no browser to drive, so setup is skipped and None is
    returned; the test itself is marked to skip there.
    """
    if os.getenv("CI"):
        return None

    # Create isolated Chrome profile
    chrome_data_dir = tmp_path_factory.mktemp("chrome_profile")
    os.environ["CHROME_USER_DATA_DIR"] = str(chrome_data_dir)

    # Attempt ChromeDriver management if webdriver_manager is available
    try:
        from webdriver_manager.chrome import ChromeDriverManager

        # Install and configure ChromeDriver
        chromedriver_path = ChromeDriverManager().install()
        os.environ["CHROMEDRIVER_PATH"] = chromedriver_path

        # Add to PATH for Selenium to find it
        path_dir = os.path.dirname(chromedriver_path)
        current_path = os.environ.get("PATH", "")
        if path_dir not in current_path:
            os.environ["PATH"] = f"{path_dir}:{current_path}"
    except ImportError:
        # webdriver_manager not available, let Selenium Manager handle driver
        pass

    return chrome_data_dir


@pytest.fixture
def dash_app():
    app = create_app()
    return app


@pytest.mark.skipif(os.getenv("CI") is not None, reason="Skip E2E tests in CI environment")
@pytest.mark.usefixtures("setup_chrome_environment")
def test_app_starts(dash_duo, dash_app):
    dash_duo.start_server(dash_app)
    dash_duo.wait_for_element(".dashboard-title", timeout=10)
    assert dash_duo.find_element(".dashboard-title").text == "Slopify Wrapped"
