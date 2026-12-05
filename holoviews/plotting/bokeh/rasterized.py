from __future__ import annotations

import param

from ...element import RasterizedPoints
from ..util import process_cmap
from .element import ElementPlot

#: datashader's default colormap, used by datashade when no cmap is given.
DATASHADER_CMAP = ["lightblue", "darkblue"]


def _import_datashader_bokeh():
    try:
        import datashader_bokeh
    except ImportError as e:
        raise ImportError(
            "Plotting RasterizedPoints, returned by rasterize and datashade with "
            "aggregation set, requires the datashader-bokeh package."
        ) from e
    return datashader_bokeh


def _is_live(plot):
    """Whether the plot is displayed with a Python process behind it that
    answers the browser: a Bokeh or Panel server, or a live notebook comm.
    Panel's save uses a plain Comm, which is not live.
    """
    if plot.renderer.mode == "server":
        return True
    comm = plot.comm
    if comm is None:
        return False
    from pyviz_comms import Comm

    return type(comm) is not Comm


def _datashader_aggregate(renderer):
    """An aggregate callback for ProgressiveStart that aggregates with
    datashader, for when datashader-rs is not installed.
    """
    import datashader as ds
    import pandas as pd

    def aggregate(columns, request):
        df = pd.DataFrame(columns)
        agg = request["agg"]
        if agg == "count_cat":
            cat = renderer.category
            df[cat] = pd.Categorical.from_codes(
                df[cat].astype("int32"), categories=renderer.categories
            )
            reduction = ds.count_cat(cat)
        elif agg == "count":
            reduction = ds.count()
        else:
            reduction = getattr(ds, agg)(renderer.values)
        canvas = ds.Canvas(
            plot_width=request["width"],
            plot_height=request["height"],
            x_range=tuple(request["x_range"]),
            y_range=tuple(request["y_range"]),
        )
        return canvas.points(df, renderer.x, renderer.y, reduction).values

    return aggregate


class RasterizedPointsPlot(ElementPlot):
    """Draws RasterizedPoints with the DatashaderRenderer of datashader-bokeh.

    The renderer aggregates and shades the points for every view of the plot.
    Without a live Python process (a static export) the points are embedded
    and aggregated in the browser. With one, a ProgressiveStart serves the
    first views from aggregates computed in Python (with datashader-rs if it
    is installed, otherwise datashader) and, if the element's aggregation
    and the capabilities the browser reports allow it, streams the points to
    the browser and hands aggregation over to it.
    """

    cnorm = param.Selector(
        default="linear",
        objects=list(RasterizedPoints._cnorms),
        doc="""
        Color normalization applied before colormapping, unless a datashade
        operation set the element's shading.""",
    )

    style_opts = [
        "cmap",
        "color_key",
        "min_alpha",
        "background",
        "spread",
        "dynspread",
        "shape",
        "threshold",
        "max_px",
        "aggregation_backend",
    ]

    selection_display = None

    _plot_methods = {}

    def __init__(self, element, **params):
        super().__init__(element, **params)
        self._progressive = None
        self._data_key = None

    @ElementPlot.document.setter
    def document(self, doc):
        ElementPlot.document.fset(self, doc)
        renderer = self.handles.get("glyph_renderer")
        if doc is not None and renderer is not None and _is_live(self):
            self._serve(renderer, self.current_frame)

    def _init_tools(self, element, callbacks=None):
        datashader_bokeh = _import_datashader_bokeh()
        tools = super()._init_tools(element, callbacks)
        hover = self.handles.get("hover")
        if hover is not None and "hv_created" in hover.tags:
            ds_hover = datashader_bokeh.DatashaderHoverTool(tags=["hv_created"])
            tools = [ds_hover if tool is hover else tool for tool in tools]
            self.handles["hover"] = ds_hover
        return tools

    def _update_hover(self, element):
        pass

    def _postprocess_hover(self, renderer, source):
        hover = self.handles.get("hover")
        if hover is None or not hasattr(hover, "renderers"):
            return
        if hover.renderers == "auto":
            hover.renderers = []
        if renderer not in hover.renderers:
            hover.renderers.append(renderer)

    def _columns(self, element):
        """The renderer's x, y, values and category columns and their data."""
        x, y = (d.name for d in element.kdims)
        if self.invert_axes:
            x, y = y, x
        data = {x: element.dimension_values(x), y: element.dimension_values(y)}
        values = category = None
        if element.column is not None:
            data[element.column] = element.dimension_values(element.column)
            if element.aggregator == "count_cat":
                category = element.column
            else:
                values = element.column
        return {"x": x, "y": y, "values": values, "category": category}, data

    def _shading(self, element, style):
        """DatashaderRenderer properties for the shading of the element."""
        shading = element.shading
        if shading is None:
            cmap = style.get("cmap")
            props = {"how": self.cnorm, "cmap": process_cmap(cmap, ncolors=256)}
            color_key = style.get("color_key")
            if "min_alpha" in style:
                props["min_alpha"] = int(style["min_alpha"])
        else:
            cmap = shading.get("cmap") or DATASHADER_CMAP
            props = {
                "how": shading["cnorm"],
                "cmap": process_cmap(cmap, ncolors=256),
                "alpha": int(shading["alpha"]),
                "min_alpha": int(shading["min_alpha"]),
            }
            color_key = shading.get("color_key")
        if callable(color_key):
            renderer = self.handles.get("glyph_renderer")
            ncat = len(renderer.categories or []) if renderer is not None else 0
            color_key = process_cmap(color_key, ncolors=max(ncat, 1))
        elif isinstance(color_key, dict):
            color_key = {str(k): v for k, v in color_key.items()}
        elif color_key is not None:
            color_key = list(color_key)
        props["color_key"] = color_key
        for opt in ("background", "spread", "dynspread", "shape", "threshold", "max_px"):
            if opt in style:
                props[opt] = style[opt]
        # The renderer's backend option, renamed because backend selects the
        # plotting backend in opts.
        if "aggregation_backend" in style:
            props["backend"] = style["aggregation_backend"]
        return props

    def _key(self, element):
        """What the renderer's data depends on. An operation re-run on a
        range change (in an overlay with elements that need it) returns new
        RasterizedPoints around the same data, which need not be sent again.
        """
        return (
            element.data,
            tuple(d.name for d in element.dimensions()),
            element.aggregator,
            element.column,
            element.aggregation,
            self.invert_axes,
        )

    @staticmethod
    def _same_key(key, other):
        return other is not None and key[0] is other[0] and key[1:] == other[1:]

    def _serve(self, renderer, element):
        """Hands the renderer's data to a new ProgressiveStart."""
        datashader_bokeh = _import_datashader_bokeh()
        if self._progressive is not None:
            self._progressive.close()
        _, data = self._columns(element)
        try:
            import datashader_rs  # noqa: F401

            aggregate = None
        except ImportError:
            aggregate = _datashader_aggregate(renderer)
        renderer.data_bounds = None
        self._progressive = datashader_bokeh.ProgressiveStart(
            renderer, data, aggregate=aggregate, aggregation=element.aggregation
        )

    def _set_data(self, renderer, element):
        if self.document is not None and _is_live(self):
            self._serve(renderer, element)
            return
        from datashader_bokeh.progressive import quantize

        _, data = self._columns(element)
        columns, names = quantize(renderer, data)
        if renderer.category is not None:
            renderer.categories = names
        renderer.source.data = columns
        renderer.aggregation = "client"

    def _init_glyphs(self, plot, element, ranges, source):
        datashader_bokeh = _import_datashader_bokeh()
        style = self.style[self.cyclic_index]
        columns, _ = self._columns(element)
        renderer = datashader_bokeh.DatashaderRenderer(agg=element.aggregator, **columns)
        plot.renderers.append(renderer)
        self.handles["glyph_renderer"] = renderer
        self.handles["source"] = self.handles["cds"] = renderer.source
        self._data_key = self._key(element)
        self._set_data(renderer, element)
        renderer.update(**self._shading(element, style))
        self._postprocess_hover(renderer, renderer.source)

    def _update_glyphs(self, element, ranges, style):
        renderer = self.handles["glyph_renderer"]
        key = self._key(element)
        if not self._same_key(key, self._data_key):
            self._data_key = key
            columns, _ = self._columns(element)
            renderer.update(agg=element.aggregator, **columns)
            self._set_data(renderer, element)
        renderer.update(**self._shading(element, style))

    def get_data(self, element, ranges, style):
        return {}, {}, style

    def cleanup(self):
        if self._progressive is not None:
            self._progressive.close()
            self._progressive = None
        super().cleanup()
