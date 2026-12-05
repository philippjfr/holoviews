from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import holoviews as hv
from holoviews.operation.datashader import datashade, rasterize

from .. import expect, wait_until

pytestmark = pytest.mark.ui

datashader_bokeh = pytest.importorskip("datashader_bokeh")

N = 20_000

# The states of the DatashaderRenderer views on the page, in document order.
STATES = """() => {
  const found = []
  const walk = (v) => {
    for (const r of (v.renderer_views?.values() ?? [])) {
      if (r.stats) found.push(r)
    }
    for (const c of (v.child_views ?? [])) walk(c)
  }
  for (const v of [...Bokeh.index]) walk(v)
  return found.map((r) => ({
    aggregation: r.model.aggregation, rows: r.model.source.get_length(), stats: {...r.stats},
    idle: !r.busy && r.stats.drawn == r.stats.frames && r.has_finished(),
  }))
}"""


def make_points(n=N):
    rng = np.random.default_rng(1)
    df = pd.DataFrame({"x": rng.normal(size=n), "y": rng.normal(size=n), "v": rng.random(n)})
    return hv.Points(df, ["x", "y"], ["v"])


def states(page):
    return page.evaluate(STATES)


def wait_states(page, check, timeout=30000):
    wait_until(lambda: bool((s := states(page)) and all(map(check, s))), page, timeout=timeout)
    return states(page)


def wait_state(page, check, timeout=30000):
    return wait_states(page, check, timeout)[0]


def zoom(page):
    plot = page.locator(".bk-events")
    bbox = plot.bounding_box()
    page.mouse.move(bbox["x"] + bbox["width"] / 2, bbox["y"] + bbox["height"] / 2)
    page.mouse.wheel(0, -300)


@pytest.mark.usefixtures("bokeh_backend")
@pytest.mark.parametrize("aggregation", ["auto", "client"])
def test_rasterize_hands_over_to_the_browser(serve_hv, aggregation):
    calls = []

    def callback():
        calls.append(1)
        return make_points()

    obj = rasterize(hv.DynamicMap(callback), aggregation=aggregation).opts(
        aggregation_backend="cpu", tools=["wheel_zoom"], active_tools=["wheel_zoom"]
    )
    page = serve_hv(obj)
    s = wait_state(page, lambda s: s["aggregation"] == "client" and s["rows"] == N and s["idle"])
    requests, aggregations = s["stats"]["requests"], s["stats"]["aggregations"]
    zoom(page)
    s = wait_state(page, lambda s: s["stats"]["aggregations"] > aggregations and s["idle"])
    # Pan and zoom aggregate in the browser: no request to the server, no re-run in Python.
    assert s["stats"]["requests"] == requests
    assert len(calls) == 1


@pytest.mark.usefixtures("bokeh_backend")
def test_rasterize_server_keeps_points_on_the_server(serve_hv):
    obj = rasterize(make_points(), aggregator="mean", aggregation="server").opts(
        aggregation_backend="cpu", tools=["wheel_zoom"], active_tools=["wheel_zoom"]
    )
    page = serve_hv(obj)
    s = wait_state(page, lambda s: s["stats"]["responses"] >= 1 and s["idle"])
    assert s["aggregation"] == "server"
    assert s["rows"] == 0
    responses = s["stats"]["responses"]
    zoom(page)
    s = wait_state(page, lambda s: s["stats"]["responses"] > responses and s["idle"])
    assert s["aggregation"] == "server"
    assert s["rows"] == 0


@pytest.mark.usefixtures("bokeh_backend")
def test_server_and_client_draw_the_same_pixels(serve_hv):
    points = make_points()
    plots = [
        datashade(points, aggregation=aggregation, cmap="fire", cnorm="linear").opts(
            aggregation_backend="cpu",
            width=400,
            height=300,
            xlim=(-3, 3),
            ylim=(-3, 3),
            toolbar=None,
        )
        for aggregation in ("server", "client")
    ]
    page = serve_hv(hv.Layout(plots).opts(shared_axes=False))
    s = wait_states(page, lambda s: s["stats"]["drawn"] >= 1 and s["idle"])
    assert [st["aggregation"] for st in s] == ["server", "client"]
    canvases = page.locator(".bk-Canvas")
    expect(canvases).to_have_count(2)
    assert canvases.nth(0).screenshot() == canvases.nth(1).screenshot()


@pytest.mark.usefixtures("bokeh_backend")
def test_rasterize_hover_shows_aggregate(serve_hv):
    obj = rasterize(make_points(), aggregation="client").opts(
        aggregation_backend="cpu", tools=["hover"]
    )
    page = serve_hv(obj)
    wait_state(page, lambda s: s["aggregation"] == "client" and s["rows"] == N and s["idle"])
    bbox = page.locator(".bk-events").bounding_box()
    page.mouse.move(bbox["x"] + bbox["width"] / 2, bbox["y"] + bbox["height"] / 2)
    page.mouse.up()
    expect(page.locator(".bk-Tooltip")).to_have_count(1)
