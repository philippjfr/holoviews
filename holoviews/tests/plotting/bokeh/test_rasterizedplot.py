from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from bokeh.document import Document

import holoviews as hv
from holoviews.operation.datashader import datashade, rasterize
from holoviews.tests._deps import ds

from .test_plot import TestBokehPlot, bokeh_renderer

datashader_bokeh = pytest.importorskip("datashader_bokeh")

# A capability report of a browser with WASM but no WebGPU.
REPORT = {
    "version": 1,
    "webgpu": None,
    "device_memory_gb": 8,
    "hardware_concurrency": 8,
    "wasm": {"available": True, "simd": True, "threads": False},
    "backends": ["wasm", "cpu"],
}

N = 1000


def make_points(n=N):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "y": rng.normal(size=n),
            "v": rng.random(n),
            "c": pd.Categorical(rng.choice(["a", "b", "c"], n)),
        }
    )
    return hv.Points(df, ["x", "y"], ["v", "c"])


def live_plot(obj):
    renderer = bokeh_renderer.instance(mode="server")
    return renderer.get_plot(obj, doc=Document())


class TestRasterizedPointsPlot(TestBokehPlot):
    def test_static_embeds_quantized_points(self):
        plot = bokeh_renderer.get_plot(rasterize(make_points(), aggregation="auto"))
        renderer = plot.handles["glyph_renderer"]
        assert isinstance(renderer, datashader_bokeh.DatashaderRenderer)
        assert renderer in plot.state.renderers
        assert renderer.aggregation == "client"
        assert (renderer.x, renderer.y, renderer.agg) == ("x", "y", "count")
        assert renderer.source.data["x"].dtype == np.float32
        assert len(renderer.source.data["x"]) == N
        assert plot.handles["source"] is renderer.source

    def test_value_and_category_columns(self):
        points = make_points()
        mean = bokeh_renderer.get_plot(rasterize(points, aggregator="mean", aggregation="client"))
        r = mean.handles["glyph_renderer"]
        assert (r.agg, r.values, r.category) == ("mean", "v", None)
        assert set(r.source.data) == {"x", "y", "v"}
        cat = bokeh_renderer.get_plot(
            rasterize(points, aggregator=ds.count_cat("c"), aggregation="client")
        )
        r = cat.handles["glyph_renderer"]
        assert (r.agg, r.values, r.category) == ("count_cat", None, "c")
        assert r.categories == ["a", "b", "c"]
        assert r.source.data["c"].dtype == np.int8

    def test_invert_axes(self):
        obj = rasterize(make_points(), aggregation="client").opts(invert_axes=True)
        r = bokeh_renderer.get_plot(obj).handles["glyph_renderer"]
        assert (r.x, r.y) == ("y", "x")

    def test_rasterize_shading_from_plot_options(self):
        obj = rasterize(make_points(), aggregation="client").opts(cmap="fire", cnorm="eq_hist")
        r = bokeh_renderer.get_plot(obj).handles["glyph_renderer"]
        assert r.how == "eq_hist"
        assert len(r.cmap) == 256
        assert r.cmap[0] == "#000000"

    def test_rasterize_default_cmap_matches_image(self):
        r = bokeh_renderer.get_plot(rasterize(make_points(), aggregation="client")).handles[
            "glyph_renderer"
        ]
        image = bokeh_renderer.get_plot(rasterize(make_points(), dynamic=False))
        assert r.how == "linear"
        assert r.cmap == list(image.handles["color_mapper"].palette)

    def test_datashade_shading(self):
        obj = datashade(make_points(), aggregation="client", cmap="fire", cnorm="log", min_alpha=0)
        r = bokeh_renderer.get_plot(obj).handles["glyph_renderer"]
        assert (r.how, r.min_alpha, r.alpha) == ("log", 0, 255)
        assert r.cmap[-1] == "#ffffff"

    def test_datashade_default_cmap_is_datashaders(self):
        r = bokeh_renderer.get_plot(datashade(make_points(), aggregation="client")).handles[
            "glyph_renderer"
        ]
        assert r.how == "eq_hist"
        assert (r.cmap[0], r.cmap[-1]) == ("lightblue", "darkblue")

    def test_color_key_style(self):
        obj = rasterize(make_points(), aggregator=ds.count_cat("c"), aggregation="client").opts(
            color_key={"a": "red", "b": "green", "c": "blue"}, spread=2, background="white"
        )
        r = bokeh_renderer.get_plot(obj).handles["glyph_renderer"]
        assert r.color_key == {"a": "red", "b": "green", "c": "blue"}
        assert (r.spread, r.background) == (2, "white")

    def test_hover_uses_datashader_hover_tool(self):
        obj = rasterize(make_points(), aggregation="client").opts(tools=["hover"])
        plot = bokeh_renderer.get_plot(obj)
        hover = plot.handles["hover"]
        assert isinstance(hover, datashader_bokeh.DatashaderHoverTool)
        assert hover in plot.state.tools
        assert hover.renderers == [plot.handles["glyph_renderer"]]

    def test_live_starts_on_the_server_then_streams(self):
        plot = live_plot(rasterize(make_points(), aggregation="auto"))
        r = plot.handles["glyph_renderer"]
        assert r.aggregation == "server"
        assert len(r.source.data["x"]) == 0
        r.set_from_json("capabilities", REPORT)
        assert len(r.source.data["x"]) == N
        r.set_from_json("received_rows", N)
        assert r.aggregation == "client"

    @pytest.mark.parametrize("aggregator", ["count", "mean", ds.count_cat("c")])
    def test_live_server_answers_aggregate_requests(self, aggregator):
        plot = live_plot(rasterize(make_points(), aggregator=aggregator, aggregation="server"))
        r = plot.handles["glyph_renderer"]
        r.set_from_json("capabilities", REPORT)
        assert len(r.source.data["x"]) == 0
        request = {
            "id": 3,
            "x_range": [-2, 2],
            "y_range": [-2, 2],
            "width": 20,
            "height": 10,
            "agg": r.agg,
            "values": r.values,
            "category": r.category,
            "categories": r.categories,
        }
        r.set_from_json("aggregate_request", request)
        assert r.aggregate_response is not None
        assert r.aggregation == "server"

    def test_live_data_update_restarts(self):
        stream = hv.streams.Pipe(data=make_points().data)
        dmap = hv.DynamicMap(
            lambda data: hv.Points(data, ["x", "y"], ["v", "c"]), streams=[stream]
        )
        plot = live_plot(rasterize(dmap, aggregation="client"))
        r = plot.handles["glyph_renderer"]
        first = plot._progressive
        r.set_from_json("capabilities", REPORT)
        r.set_from_json("received_rows", N)
        assert r.aggregation == "client"
        stream.send(make_points(500).data)
        assert first.state == "closed"
        assert plot._progressive is not first
        # The browser's report is already there, so the new points stream at once.
        assert len(r.source.data["x"]) == 500

    def test_range_update_does_not_resend_points(self):
        points = make_points()
        obj = rasterize(points * hv.Curve([1, 2, 3]), aggregation="auto")
        plot = live_plot(obj)
        sub = next(p for p in plot.subplots.values() if hasattr(p, "_progressive"))
        first = sub._progressive
        assert first is not None
        stream = next(s for s in obj.streams if isinstance(s, hv.streams.RangeXY))
        stream.event(x_range=(-1, 1), y_range=(-1, 1))
        assert sub._progressive is first
