// tests/gtest/graphics_scene_test.cpp — Phase 1 Model-First Handle Graphics tests
// Dual-engine (TreeWalker + Bytecode VM): Root (16), Figure (68), Theme (2),
// Placeholder/gobjects, cascading defaults, paired Mode properties, vector get/set,
// findobj/findall/allchild/ancestor/copyobj/reset, and SceneChangeLog.

#include <keel/core.h>
#include <numkit/core/reactive_session.hpp>
#include <numkit/graphics/graphics_scene.hpp>
#include "dual_engine_fixture.hpp"

using namespace m_test;

class GraphicsSceneTest : public DualEngineTest {};

TEST_P(GraphicsSceneTest, RootAll16PropertiesAndBasics)
{
    eval("g = groot;"
         "p = properties(g);"
         "s = get(g);"
         "fns = fieldnames(s);");
    EXPECT_EQ(evalString("class(g)"), "matlab.ui.Root");
    EXPECT_EQ(evalString("g.Type"), "root");
    EXPECT_EQ(evalString("get(0, 'Type')"), "root");
    EXPECT_EQ(evalScalar("numel(p)"), 16.0);
    EXPECT_EQ(evalScalar("numel(fns)"), 16.0);
    EXPECT_EQ(evalString("g.Units"), "pixels");
    EXPECT_DOUBLE_EQ(evalScalar("g.ScreenDepth"), 32.0);
    EXPECT_DOUBLE_EQ(evalScalar("g.ScreenPixelsPerInch"), 96.0);
    EXPECT_EQ(evalString("g.FixedWidthFontName"), "Courier New");
    EXPECT_EQ(evalString("g.ShowHiddenHandles"), "off");
    EXPECT_EQ(evalString("g.HandleVisibility"), "on");
    EXPECT_TRUE(evalBool("isempty(g.CurrentFigure)"));
    EXPECT_TRUE(evalBool("isempty(g.Children)"));
    EXPECT_TRUE(evalBool("isempty(g.Parent)"));
    EXPECT_TRUE(evalBool("isempty(g.CallbackObject)"));
    EXPECT_TRUE(evalBool("isprop(g, 'ScreenSize')"));
    EXPECT_FALSE(evalBool("isprop(g, 'NoSuchProp')"));

    // Read-only properties on Root must reject assignment
    EXPECT_THROW(eval("g.Type = 'figure';"), numkit::Error);
    EXPECT_THROW(eval("g.MonitorPositions = [1 1 800 600];"), numkit::Error);
    EXPECT_THROW(eval("delete(g);"), numkit::Error);

    // Enum unique prefix & OnOff logical/numeric acceptance
    eval("g.Units = 'norm'; g.ShowHiddenHandles = true; g.Tag = 'myroot'; g.UserData = [1 2 3];");
    EXPECT_EQ(evalString("g.Units"), "normalized");
    EXPECT_EQ(evalString("g.ShowHiddenHandles"), "on");
    EXPECT_EQ(evalString("g.Tag"), "myroot");
    EXPECT_DOUBLE_EQ(evalScalar("g.UserData(3)"), 3.0);
}

TEST_P(GraphicsSceneTest, FigureAll68PropertiesSyncedGroupsAndTheme)
{
    eval("f = figure('Visible', 'off', 'Name', 'MainFig', 'Tag', 'fig1');"
         "p = properties(f);"
         "s = get(f);"
         "fns = fieldnames(s);");
    EXPECT_EQ(evalString("class(f)"), "matlab.ui.Figure");
    EXPECT_EQ(evalString("f.Type"), "figure");
    EXPECT_EQ(evalScalar("numel(p)"), 68.0);
    EXPECT_EQ(evalScalar("numel(fns)"), 68.0);
    EXPECT_EQ(evalString("f.Visible"), "off");
    EXPECT_EQ(evalString("f.Name"), "MainFig");
    EXPECT_EQ(evalString("f.Tag"), "fig1");
    EXPECT_DOUBLE_EQ(evalScalar("f.Number"), 1.0);
    EXPECT_EQ(evalString("f.NumberTitle"), "on");
    EXPECT_EQ(evalString("f.IntegerHandle"), "on");
    EXPECT_EQ(evalString("f.NextPlot"), "add");
    EXPECT_EQ(evalString("f.BeingDeleted"), "off");
    EXPECT_EQ(evalScalar("size(f.Colormap, 1)"), 256.0);
    EXPECT_EQ(evalScalar("size(f.Colormap, 2)"), 3.0);
    EXPECT_EQ(evalScalar("numel(f.Alphamap)"), 64.0);
    EXPECT_EQ(evalScalar("size(f.PointerShapeCData, 1)"), 16.0);
    EXPECT_EQ(evalScalar("size(f.PointerShapeCData, 2)"), 16.0);

    // Paired Mode properties: Renderer/RendererMode, PaperPosition/PaperPositionMode
    EXPECT_EQ(evalString("f.RendererMode"), "auto");
    EXPECT_EQ(evalString("f.PaperPositionMode"), "auto");
    eval("f.Renderer = 'painters'; f.PaperPosition = [1 1 6 4];");
    EXPECT_EQ(evalString("f.Renderer"), "painters");
    EXPECT_EQ(evalString("f.RendererMode"), "manual");
    EXPECT_EQ(evalString("f.PaperPositionMode"), "manual");

    // Position / InnerPosition / OuterPosition synchronization
    eval("f.Position = [100 120 800 600];");
    EXPECT_DOUBLE_EQ(evalScalar("f.InnerPosition(3)"), 800.0);
    EXPECT_DOUBLE_EQ(evalScalar("f.OuterPosition(4)"), 600.0);

    // PaperType <-> PaperSize <-> PaperOrientation synchronization
    eval("f.PaperType = 'A4';");
    EXPECT_NEAR(evalScalar("f.PaperSize(1)"), 8.2677165, 1e-4);
    EXPECT_NEAR(evalScalar("f.PaperSize(2)"), 11.692913, 1e-4);
    eval("f.PaperOrientation = 'landscape';");
    EXPECT_NEAR(evalScalar("f.PaperSize(1)"), 11.692913, 1e-4);
    EXPECT_NEAR(evalScalar("f.PaperSize(2)"), 8.2677165, 1e-4);
    eval("f.PaperSize = [10 20];");
    EXPECT_EQ(evalString("f.PaperType"), "<custom>");
    EXPECT_DOUBLE_EQ(evalScalar("f.PaperSize(1)"), 10.0);

    // ColorSpec: short name, long name, hex, RGB, 'none'
    eval("f.Color = 'r';");
    EXPECT_DOUBLE_EQ(evalScalar("f.Color(1)"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("f.Color(2)"), 0.0);
    eval("f.Color = '#336699';");
    EXPECT_NEAR(evalScalar("f.Color(1)"), 51.0 / 255.0, 1e-12);
    EXPECT_NEAR(evalScalar("f.Color(2)"), 102.0 / 255.0, 1e-12);
    EXPECT_NEAR(evalScalar("f.Color(3)"), 153.0 / 255.0, 1e-12);
    eval("f.Color = 'none';");
    EXPECT_EQ(evalString("f.Color"), "none");

    // Theme object (Name read-only, BaseColorStyle read-write) & Figure.Theme shorthand
    EXPECT_EQ(evalString("class(f.Theme)"), "matlab.graphics.theme.GraphicsTheme");
    EXPECT_EQ(evalString("f.Theme.BaseColorStyle"), "light");
    EXPECT_EQ(evalString("f.Theme.Name"), "Light Theme");
    eval("f.Theme = 'dark';");
    EXPECT_EQ(evalString("f.Theme.BaseColorStyle"), "dark");
    EXPECT_EQ(evalString("f.Theme.Name"), "Dark Theme");
    EXPECT_EQ(evalString("f.ThemeMode"), "manual");
    EXPECT_THROW(eval("f.Theme.Name = 'Custom';"), numkit::Error);

    // Callback storage (@fn, cell, char, [])
    eval("f.CloseRequestFcn = @(src, evt) disp('closing');"
         "f.KeyPressFcn = {@(a, b) a, 42};"
         "f.DeleteFcn = [];");
    EXPECT_EQ(evalString("f.DeleteFcn"), "");

    // Read-only & validation rejections
    EXPECT_THROW(eval("f.Number = 99;"), numkit::Error);
    EXPECT_THROW(eval("f.Type = 'axes';"), numkit::Error);
    EXPECT_THROW(eval("f.BeingDeleted = 'on';"), numkit::Error);
    EXPECT_THROW(eval("f.Renderer = 'vulkan';"), numkit::Error);
    EXPECT_THROW(eval("f.Color = [2 0 0];"), numkit::Error);
    EXPECT_THROW(eval("f.Colormap = [1 2];"), numkit::Error);
    EXPECT_THROW(eval("f.NoSuchProperty;"), numkit::Error);
}

TEST_P(GraphicsSceneTest, NumberingChildrenOrderIntegerHandleAndDefaults)
{
    eval("f1 = figure('Visible', 'off');"
         "f2 = figure('Visible', 'off');"
         "f5 = figure(5); set(f5, 'Visible', 'off');"
         "f3 = figure('Visible', 'off');"
         "ch = get(groot, 'Children');");
    EXPECT_DOUBLE_EQ(evalScalar("f1.Number"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("f2.Number"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("f5.Number"), 5.0);
    EXPECT_DOUBLE_EQ(evalScalar("f3.Number"), 3.0);
    // Children order is newest-first: [3 5 2 1]
    EXPECT_DOUBLE_EQ(evalScalar("numel(ch)"), 4.0);
    EXPECT_DOUBLE_EQ(evalScalar("ch(1).Number"), 3.0);
    EXPECT_DOUBLE_EQ(evalScalar("ch(2).Number"), 5.0);
    EXPECT_DOUBLE_EQ(evalScalar("ch(3).Number"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("ch(4).Number"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("get(groot, 'CurrentFigure').Number"), 3.0);

    // IntegerHandle toggle
    eval("f3.IntegerHandle = 'off';");
    EXPECT_TRUE(evalBool("isempty(f3.Number)"));
    eval("f3.IntegerHandle = 'on';");
    EXPECT_DOUBLE_EQ(evalScalar("f3.Number"), 3.0);

    // Cascading defaults: defaultFigureColor, 'default', 'factory', 'remove'
    eval("set(groot, 'defaultFigureColor', [0.2 0.3 0.4]);"
         "fd = figure('Visible', 'off');"
         "c_inh = fd.Color;"
         "set(fd, 'Color', 'r');"
         "c_red = fd.Color;"
         "set(fd, 'Color', 'default');"
         "c_def = fd.Color;"
         "set(fd, 'Color', 'factory');"
         "c_fac = fd.Color;"
         "set(groot, 'defaultFigureColor', 'remove');"
         "fd2 = figure('Visible', 'off');"
         "c_rem = fd2.Color;");
    EXPECT_NEAR(evalScalar("c_inh(1)"), 0.2, 1e-12);
    EXPECT_NEAR(evalScalar("c_red(1)"), 1.0, 1e-12);
    EXPECT_NEAR(evalScalar("c_def(1)"), 0.2, 1e-12);
    EXPECT_NEAR(evalScalar("c_fac(1)"), 0.94, 1e-12);
    EXPECT_NEAR(evalScalar("c_rem(1)"), 0.94, 1e-12);
}

TEST_P(GraphicsSceneTest, HandleOpsFindobjVectorSetGetCopyResetAndGobjects)
{
    eval("f1 = figure('Visible', 'off', 'Tag', 'alpha', 'Name', 'N1');"
         "f2 = figure('Visible', 'off', 'Tag', 'beta', 'Name', 'N2');"
         "fh = figure('Visible', 'off', 'HandleVisibility', 'off', 'Tag', 'secret');");

    // HandleVisibility filtering: findobj vs findall, groot.Children vs allchild(groot)
    EXPECT_DOUBLE_EQ(evalScalar("numel(findobj(groot, 'Tag', 'secret'))"), 0.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(findall(groot, 'Tag', 'secret'))"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(get(groot, 'Children'))"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(allchild(groot))"), 3.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(findobj(groot, 'Tag', 'alpha', '-or', 'Tag', 'beta'))"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(findobj(groot, '-regexp', 'Tag', '^al'))"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(findobj(groot, '-isa', 'matlab.ui.Figure'))"), 2.0);

    // ancestor
    eval("anc = ancestor(f1, 'root');");
    EXPECT_TRUE(evalBool("anc == groot"));

    // copyobj
    eval("fc = copyobj(f1, groot);");
    EXPECT_EQ(evalString("fc.Tag"), "alpha");
    EXPECT_TRUE(evalBool("fc ~= f1"));

    // Vector get / set and cell set
    eval("arr = [f1; f2];"
         "set(arr, 'Tag', 'batch');"
         "gv = get(arr, 'Tag');"
         "set(arr, {'Tag', 'Name'}, {'t1', 'm1'; 't2', 'm2'});"
         "gv2 = get(arr, {'Tag', 'Name'});");
    EXPECT_EQ(evalString("gv{1}"), "batch");
    EXPECT_EQ(evalString("gv{2}"), "batch");
    EXPECT_EQ(evalString("gv2{1, 1}"), "t1");
    EXPECT_EQ(evalString("gv2{2, 2}"), "m2");

    // reset(f) preserves Position and Units, resets Tag and Name
    eval("f1.Position = [11 22 333 444]; f1.Units = 'points'; reset(f1);");
    EXPECT_EQ(evalString("f1.Tag"), "");
    EXPECT_EQ(evalString("f1.Name"), "");
    EXPECT_EQ(evalString("f1.Units"), "points");
    EXPECT_DOUBLE_EQ(evalScalar("f1.Position(3)"), 333.0);

    // gobjects & GraphicsPlaceholder: isvalid==true, isgraphics==false, ishandle==false
    eval("gp = gobjects(2, 3);");
    EXPECT_EQ(evalString("class(gp)"), "matlab.graphics.GraphicsPlaceholder");
    EXPECT_TRUE(evalBool("all(isvalid(gp(:)))"));
    EXPECT_FALSE(evalBool("any(isgraphics(gp(:)))"));
    EXPECT_FALSE(evalBool("any(ishandle(gp(:)))"));
    EXPECT_TRUE(evalBool("isvalid(f1) && isgraphics(f1, 'figure') && ishandle(f1) && ishandle(0)"));

    // close all leaves hidden figure; close all force closes hidden too
    eval("close('all');");
    EXPECT_DOUBLE_EQ(evalScalar("numel(get(groot, 'Children'))"), 0.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(allchild(groot))"), 1.0);
    EXPECT_FALSE(evalBool("isvalid(f1)"));
    EXPECT_TRUE(evalBool("isvalid(fh)"));
    eval("close('all', 'force');");
    EXPECT_DOUBLE_EQ(evalScalar("numel(allchild(groot))"), 0.0);
    EXPECT_FALSE(evalBool("isvalid(fh)"));
}

TEST_P(GraphicsSceneTest, SceneChangeLogRecordsLifecycleEvents)
{
    auto &scene = engine.graphicsScene();
    const keel::u64 g0 = scene.generation();
    eval("f = figure('Visible', 'off', 'Name', 'Obs'); f.Tag = 't'; close(f);");
    auto evs = scene.pollEvents(g0);
    EXPECT_GT(evs.size(), 3u);
    bool sawCreated = false, sawProp = false, sawDeleted = false;
    for (const auto &ev : evs) {
        if (ev.kind == numkit::gfx::SceneEventKind::NodeCreated) sawCreated = true;
        if (ev.kind == numkit::gfx::SceneEventKind::PropertyChanged && ev.propName == "Tag") sawProp = true;
        if (ev.kind == numkit::gfx::SceneEventKind::NodeDeleted) sawDeleted = true;
    }
    EXPECT_TRUE(sawCreated);
    EXPECT_TRUE(sawProp);
    EXPECT_TRUE(sawDeleted);
}

TEST_P(GraphicsSceneTest, Phase2All8ClassesExactPropertyCounts)
{
    eval("f = figure('Visible', 'off');"
         "ax = axes(f);"
         "xr = ax.XAxis;"
         "tx = text(ax, 0.5, 0.5, 'hi');"
         "lg = legend(ax, {'a', 'b'});"
         "cb = colorbar(ax);"
         "cl = xline(ax, 0.5, '--r', 'mid');"
         "f2 = figure('Visible', 'off');"
         "pax = polaraxes(f2);"
         "f3 = figure('Visible', 'off');"
         "tl = tiledlayout(f3, 2, 2);");

    EXPECT_EQ(evalString("class(ax)"),  "matlab.graphics.axis.Axes");
    EXPECT_EQ(evalString("class(xr)"),  "matlab.graphics.axis.decorator.NumericRuler");
    EXPECT_EQ(evalString("class(pax)"), "matlab.graphics.axis.PolarAxes");
    EXPECT_EQ(evalString("class(tl)"),  "matlab.graphics.layout.TiledChartLayout");
    EXPECT_EQ(evalString("class(tx)"),  "matlab.graphics.primitive.Text");
    EXPECT_EQ(evalString("class(lg)"),  "matlab.graphics.illustration.Legend");
    EXPECT_EQ(evalString("class(cb)"),  "matlab.graphics.illustration.ColorBar");
    EXPECT_EQ(evalString("class(cl)"),  "matlab.graphics.chart.decoration.ConstantLine");

    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(ax))"),  156.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(fieldnames(get(ax)))"), 156.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(xr))"),  35.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(fieldnames(get(xr)))"), 35.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(pax))"), 110.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(fieldnames(get(pax)))"), 110.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(tl))"),  30.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(fieldnames(get(tl)))"), 30.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(tx))"),  44.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(fieldnames(get(tx)))"), 44.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(lg))"),  44.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(fieldnames(get(lg)))"), 44.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(cb))"),  42.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(fieldnames(get(cb)))"), 42.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(cl))"),  41.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(fieldnames(get(cl)))"), 41.0);
}

TEST_P(GraphicsSceneTest, AxesRulerBidirectionalSyncAutoTicksAndFontCascade)
{
    eval("f = figure('Visible', 'off'); ax = axes(f);");
    EXPECT_EQ(evalString("ax.XLimMode"), "auto");
    EXPECT_EQ(evalString("ax.XTickMode"), "auto");

    // Axes -> Ruler sync + auto nice-ticks recomputation
    eval("ax.XLim = [0 10];");
    EXPECT_EQ(evalString("ax.XLimMode"), "manual");
    EXPECT_DOUBLE_EQ(evalScalar("ax.XAxis.Limits(1)"), 0.0);
    EXPECT_DOUBLE_EQ(evalScalar("ax.XAxis.Limits(2)"), 10.0);
    EXPECT_EQ(evalString("ax.XAxis.LimitsMode"), "manual");
    EXPECT_DOUBLE_EQ(evalScalar("ax.XTick(1)"), 0.0);
    EXPECT_DOUBLE_EQ(evalScalar("ax.XTick(end)"), 10.0);
    EXPECT_DOUBLE_EQ(evalScalar("ax.XAxis.TickValues(end)"), 10.0);

    // Ruler -> Axes bidirectional sync
    eval("ax.XAxis.Limits = [-5 5]; ax.XAxis.Direction = 'reverse'; ax.XAxis.Scale = 'log';");
    EXPECT_DOUBLE_EQ(evalScalar("ax.XLim(1)"), -5.0);
    EXPECT_DOUBLE_EQ(evalScalar("ax.XLim(2)"), 5.0);
    EXPECT_EQ(evalString("ax.XDir"), "reverse");
    EXPECT_EQ(evalString("ax.XScale"), "log");

    // Manual tick override switches XTickMode to manual; reverting to auto regenerates ticks
    eval("ax.XScale = 'linear'; ax.XLim = [0 10]; ax.XTick = [0 3 7 10];");
    EXPECT_EQ(evalString("ax.XTickMode"), "manual");
    EXPECT_DOUBLE_EQ(evalScalar("numel(ax.XTick)"), 4.0);
    eval("ax.XTickMode = 'auto';");
    EXPECT_EQ(evalString("ax.XTickMode"), "auto");
    EXPECT_GT(evalScalar("numel(ax.XTick)"), 4.0);

    // FontSize cascade to Title (1.1x), XLabel (1.1x), YLabel (1.1x), XAxis (1x)
    eval("ax.FontSize = 14;");
    EXPECT_NEAR(evalScalar("ax.Title.FontSize"), 15.4, 1e-12);
    EXPECT_NEAR(evalScalar("ax.XLabel.FontSize"), 15.4, 1e-12);
    EXPECT_NEAR(evalScalar("ax.YLabel.FontSize"), 15.4, 1e-12);
    EXPECT_DOUBLE_EQ(evalScalar("ax.XAxis.FontSize"), 14.0);

    // Invalid limits (lo >= hi) must throw
    EXPECT_THROW(eval("ax.XLim = [5 5];"), numkit::Error);
    EXPECT_THROW(eval("ax.YLim = [10 2];"), numkit::Error);
}

TEST_P(GraphicsSceneTest, HoldClaYYAxisLinkAxesAndSubplotTiledLayout)
{
    eval("f = figure('Visible', 'off'); ax = axes(f);");
    EXPECT_FALSE(evalBool("ishold(ax)"));
    eval("hold(ax, 'on');");
    EXPECT_TRUE(evalBool("ishold(ax)"));
    EXPECT_EQ(evalString("ax.NextPlot"), "add");
    eval("hold(ax, 'off');");
    EXPECT_FALSE(evalBool("ishold(ax)"));
    EXPECT_EQ(evalString("ax.NextPlot"), "replace");

    // yyaxis left/right creates 2x1 YAxis with independent limits and labels
    eval("yyaxis(ax, 'left'); ylim(ax, [0 10]); ylabel(ax, 'LeftY');"
         "yyaxis(ax, 'right'); ylim(ax, [100 500]); ylabel(ax, 'RightY');");
    EXPECT_DOUBLE_EQ(evalScalar("numel(ax.YAxis)"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("ax.YLim(2)"), 500.0);
    EXPECT_EQ(evalString("ax.YLabel.String"), "RightY");
    eval("yyaxis(ax, 'left');");
    EXPECT_DOUBLE_EQ(evalScalar("ax.YLim(2)"), 10.0);
    EXPECT_EQ(evalString("ax.YLabel.String"), "LeftY");

    // cla clears children; cla('reset') also clears labels and resets properties
    eval("text(ax, 0.2, 0.2, 'tmp'); xline(ax, 1.0);");
    EXPECT_DOUBLE_EQ(evalScalar("numel(ax.Children)"), 2.0);
    eval("cla(ax);");
    EXPECT_DOUBLE_EQ(evalScalar("numel(ax.Children)"), 0.0);
    EXPECT_EQ(evalString("ax.YLabel.String"), "LeftY");
    eval("cla(ax, 'reset');");
    EXPECT_EQ(evalString("ax.YLabel.String"), "");

    // subplot + linkaxes
    eval("f2 = figure('Visible', 'off');"
         "a1 = subplot(2, 1, 1); xlim(a1, [0 5]);"
         "a2 = subplot(2, 1, 2); xlim(a2, [2 10]);"
         "linkaxes([a1 a2], 'x');");
    // Union on link -> [0 10] on both
    EXPECT_DOUBLE_EQ(evalScalar("a1.XLim(1)"), 0.0);
    EXPECT_DOUBLE_EQ(evalScalar("a1.XLim(2)"), 10.0);
    EXPECT_DOUBLE_EQ(evalScalar("a2.XLim(2)"), 10.0);
    // Changing one propagates to the other
    eval("xlim(a1, [-3 7]);");
    EXPECT_DOUBLE_EQ(evalScalar("a2.XLim(1)"), -3.0);
    EXPECT_DOUBLE_EQ(evalScalar("a2.XLim(2)"), 7.0);
    // Unlink breaks propagation
    eval("linkaxes([a1 a2], 'off'); xlim(a1, [1 2]);");
    EXPECT_DOUBLE_EQ(evalScalar("a2.XLim(2)"), 7.0);

    // tiledlayout + nexttile
    eval("f3 = figure('Visible', 'off');"
         "tl = tiledlayout(f3, 2, 3, 'TileSpacing', 'compact', 'Padding', 'tight');"
         "t1 = nexttile(tl); t2 = nexttile(tl, 4, [1 2]);");
    EXPECT_DOUBLE_EQ(evalScalar("tl.GridSize(1)"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("tl.GridSize(2)"), 3.0);
    EXPECT_EQ(evalString("tl.TileSpacing"), "compact");
    EXPECT_EQ(evalString("tl.Padding"), "tight");
    EXPECT_DOUBLE_EQ(evalScalar("t1.Layout.Tile"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("t2.Layout.Tile"), 4.0);
    EXPECT_DOUBLE_EQ(evalScalar("t2.Layout.TileSpan(2)"), 2.0);
    EXPECT_TRUE(evalBool("t1.Parent == tl"));
}

TEST_P(GraphicsSceneTest, PolarAxesDecorationsAndCascadingDefaults)
{
    // Cascading defaults via groot & Figure
    eval("set(groot, 'defaultAxesFontSize', 12);"
         "f = figure('Visible', 'off');"
         "set(f, 'defaultTextColor', 'r');"
         "ax = axes(f);"
         "tx = text(ax, 1, 2, 'hello');"
         "set(groot, 'defaultAxesFontSize', 'remove');");
    EXPECT_DOUBLE_EQ(evalScalar("ax.FontSize"), 12.0);
    EXPECT_DOUBLE_EQ(evalScalar("tx.Color(1)"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("tx.Color(2)"), 0.0);
    EXPECT_DOUBLE_EQ(evalScalar("tx.Position(1)"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("tx.Position(2)"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("tx.Position(3)"), 0.0);

    // Legend, ColorBar (CLim sync), xline/yline (vector creation)
    eval("lg = legend(ax, {'s1', 's2'}, 'Location', 'northwest', 'Box', 'off');"
         "lg.Title.String = 'Curves';"
         "cb = colorbar(ax, 'southoutside');"
         "cb.Label.String = 'Intensity';"
         "clim(ax, [-2 8]);"
         "xls = xline(ax, [1 2 3], '--b', 'cut');");
    EXPECT_EQ(evalString("lg.Location"), "northwest");
    EXPECT_EQ(evalString("lg.Box"), "off");
    EXPECT_EQ(evalString("lg.Title.String"), "Curves");
    EXPECT_TRUE(evalBool("ax.Legend == lg"));
    EXPECT_EQ(evalString("cb.Location"), "southoutside");
    EXPECT_EQ(evalString("cb.Label.String"), "Intensity");
    EXPECT_DOUBLE_EQ(evalScalar("cb.Limits(1)"), -2.0);
    EXPECT_DOUBLE_EQ(evalScalar("cb.Limits(2)"), 8.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(xls)"), 3.0);
    EXPECT_EQ(evalString("xls(2).InterceptAxis"), "x");
    EXPECT_DOUBLE_EQ(evalScalar("xls(2).Value"), 2.0);
    EXPECT_EQ(evalString("xls(2).LineStyle"), "--");
    EXPECT_EQ(evalString("xls(2).Label"), "cut");

    // PolarAxes & polar limit/tick builtins
    eval("fp = figure('Visible', 'off');"
         "pax = polaraxes(fp);"
         "rlim(pax, [0 5]);"
         "thetalim(pax, [0 180]);"
         "rticks(pax, [0 2.5 5]);"
         "thetaticks(pax, [0 90 180]);"
         "grid(pax, 'off');");
    EXPECT_DOUBLE_EQ(evalScalar("pax.RLim(2)"), 5.0);
    EXPECT_DOUBLE_EQ(evalScalar("pax.ThetaLim(2)"), 180.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(pax.RTick)"), 3.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(pax.ThetaTick)"), 3.0);
    EXPECT_EQ(evalString("pax.RGrid"), "off");
    EXPECT_EQ(evalString("pax.ThetaGrid"), "off");
    EXPECT_TRUE(evalBool("isgraphics(pax.RAxis) && isgraphics(pax.ThetaAxis)"));
}

TEST_P(GraphicsSceneTest, Phase3All15ChartClassesExactPropertyCounts)
{
    eval("f = figure('Visible', 'off'); ax = axes(f); hold(ax, 'on');"
         "h_ln = plot(ax, [0 1], [0 1]);"
         "h_sc = scatter(ax, [1 2], [3 4]);"
         "h_br = bar(ax, [1 2 3]);"
         "h_sf = surf(ax, [1 2; 3 4]);"
         "h_pt = patch(ax, [0 1 0], [0 0 1], 'r');"
         "h_qv = quiver(ax, [0 1], [0 1], [1 0], [0 1]);"
         "[~, h_ct] = contour(ax, peaks(6));"
         "h_st = stem(ax, [1 2 3]);"
         "h_eb = errorbar(ax, [1 2], [3 4], [0.5 0.5]);"
         "h_hg = histogram(ax, [1 2 2 3 3 3]);"
         "h_ar = area(ax, [1 2 3]);"
         "h_im = image(ax, [1 2; 3 4]);"
         "h_sr = stairs(ax, [1 2 3]);"
         "h_al = animatedline(ax);"
         "h_tb = annotation(f, 'textbox', [0.2 0.2 0.3 0.1], 'String', 'box');");

    EXPECT_EQ(evalString("class(h_ln)"), "matlab.graphics.chart.primitive.Line");
    EXPECT_EQ(evalString("class(h_sc)"), "matlab.graphics.chart.primitive.Scatter");
    EXPECT_EQ(evalString("class(h_br)"), "matlab.graphics.chart.primitive.Bar");
    EXPECT_EQ(evalString("class(h_sf)"), "matlab.graphics.chart.primitive.Surface");
    EXPECT_EQ(evalString("class(h_pt)"), "matlab.graphics.primitive.Patch");
    EXPECT_EQ(evalString("class(h_qv)"), "matlab.graphics.chart.primitive.Quiver");
    EXPECT_EQ(evalString("class(h_ct)"), "matlab.graphics.chart.primitive.Contour");
    EXPECT_EQ(evalString("class(h_st)"), "matlab.graphics.chart.primitive.Stem");
    EXPECT_EQ(evalString("class(h_eb)"), "matlab.graphics.chart.primitive.ErrorBar");
    EXPECT_EQ(evalString("class(h_hg)"), "matlab.graphics.chart.primitive.Histogram");
    EXPECT_EQ(evalString("class(h_ar)"), "matlab.graphics.chart.primitive.Area");
    EXPECT_EQ(evalString("class(h_im)"), "matlab.graphics.primitive.Image");
    EXPECT_EQ(evalString("class(h_sr)"), "matlab.graphics.chart.primitive.Stair");
    EXPECT_EQ(evalString("class(h_al)"), "matlab.graphics.animation.AnimatedLine");
    EXPECT_EQ(evalString("class(h_tb)"), "matlab.graphics.shape.TextBox");

    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(h_ln))"), 50.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(fieldnames(get(h_ln)))"), 50.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(h_sc))"), 63.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(h_br))"), 57.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(h_sf))"), 60.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(h_pt))"), 58.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(h_qv))"), 54.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(h_ct))"), 50.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(h_st))"), 49.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(h_eb))"), 48.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(h_hg))"), 41.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(h_ar))"), 39.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(h_im))"), 27.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(h_sr))"), 42.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(h_al))"), 34.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(h_tb))"), 38.0);
    EXPECT_EQ(evalString("h_ln.Visible"), "on");
}

TEST_P(GraphicsSceneTest, Phase3LiveAutoLimitsColorOrderAndNextPlot)
{
    eval("f = figure('Visible', 'off'); ax = axes(f);"
         "h1 = plot(ax, [0 10], [0 20]);");
    EXPECT_DOUBLE_EQ(evalScalar("ax.XLim(1)"), 0.0);
    EXPECT_DOUBLE_EQ(evalScalar("ax.XLim(2)"), 10.0);
    EXPECT_DOUBLE_EQ(evalScalar("ax.YLim(2)"), 20.0);
    EXPECT_DOUBLE_EQ(evalScalar("ax.XAxis.Limits(2)"), 10.0);
    EXPECT_DOUBLE_EQ(evalScalar("h1.SeriesIndex"), 1.0);

    // Live YData mutation automatically updates Axes.YLim when YLimMode == 'auto'
    eval("h1.YData = [0 100];");
    EXPECT_DOUBLE_EQ(evalScalar("ax.YLim(2)"), 100.0);
    EXPECT_DOUBLE_EQ(evalScalar("ax.YAxis.Limits(2)"), 100.0);

    // hold on cycles ColorOrderIndex and appends Children
    eval("hold(ax, 'on'); h2 = plot(ax, [0 5], [0 50]);");
    EXPECT_DOUBLE_EQ(evalScalar("numel(ax.Children)"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("h2.SeriesIndex"), 2.0);
    EXPECT_TRUE(evalBool("any(h1.Color ~= h2.Color)"));

    // Deleting h1 recomputes auto limits down to h2's range [0 50]
    eval("delete(h1);");
    EXPECT_DOUBLE_EQ(evalScalar("numel(ax.Children)"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("ax.YLim(2)"), 50.0);

    // hold off -> new plot replaces previous children and resets SeriesIndex to 1
    eval("hold(ax, 'off'); h3 = plot(ax, [1 2], [3 4]);");
    EXPECT_DOUBLE_EQ(evalScalar("numel(ax.Children)"), 1.0);
    EXPECT_FALSE(evalBool("isvalid(h2)"));
    EXPECT_DOUBLE_EQ(evalScalar("h3.SeriesIndex"), 1.0);
}

TEST_P(GraphicsSceneTest, Phase3BarHistogramPatchAnimatedLineAndAnnotation)
{
    // Histogram live Normalization & NumBins recomputation
    eval("f = figure('Visible', 'off'); ax = axes(f);"
         "h = histogram(ax, [1 1 2 2 2 3 4 4], 4);"
         "v_cnt = h.Values;"
         "h.Normalization = 'probability';"
         "v_prob = h.Values;"
         "h.Normalization = 'cdf';"
         "v_cdf = h.Values;");
    EXPECT_DOUBLE_EQ(evalScalar("sum(v_cnt)"), 8.0);
    EXPECT_NEAR(evalScalar("sum(v_prob)"), 1.0, 1e-12);
    EXPECT_NEAR(evalScalar("v_cdf(end)"), 1.0, 1e-12);

    // Patch bidirectional XData/YData <-> Vertices/Faces sync
    eval("p = patch(ax, [0 2 0], [0 0 3], 'g');");
    EXPECT_DOUBLE_EQ(evalScalar("size(p.Vertices, 1)"), 3.0);
    EXPECT_DOUBLE_EQ(evalScalar("p.Vertices(2, 1)"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("p.Vertices(3, 2)"), 3.0);
    EXPECT_DOUBLE_EQ(evalScalar("p.FaceColor(2)"), 1.0);
    eval("p.Vertices = [0 0; 5 0; 5 4; 0 4]; p.Faces = [1 2 3 4];");
    EXPECT_DOUBLE_EQ(evalScalar("max(p.XData(:))"), 5.0);
    EXPECT_DOUBLE_EQ(evalScalar("max(p.YData(:))"), 4.0);

    // AnimatedLine addpoints / getpoints / clearpoints / MaximumNumPoints
    eval("cla(ax, 'reset'); an = animatedline(ax, 'MaximumNumPoints', 3);"
         "addpoints(an, [1 2], [10 20]);"
         "addpoints(an, [3 4], [30 40]);"
         "[axp, ayp] = getpoints(an);");
    EXPECT_DOUBLE_EQ(evalScalar("numel(axp)"), 3.0);
    EXPECT_DOUBLE_EQ(evalScalar("axp(1)"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("ayp(3)"), 40.0);
    EXPECT_DOUBLE_EQ(evalScalar("ax.YLim(2)"), 40.0);
    eval("clearpoints(an); [axp2, ayp2] = getpoints(an);");
    EXPECT_DOUBLE_EQ(evalScalar("numel(axp2)"), 0.0);

    // imagesc sets YDir='reverse', CDataMapping='scaled', CLim
    eval("im = imagesc(ax, [1 2 3; 4 5 6]);");
    EXPECT_EQ(evalString("ax.YDir"), "reverse");
    EXPECT_EQ(evalString("im.CDataMapping"), "scaled");
    EXPECT_DOUBLE_EQ(evalScalar("ax.CLim(1)"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("ax.CLim(2)"), 6.0);

    // fplot & annotation TextBox
    eval("fl = fplot(ax, @(x) x.^2, [0 4]);"
         "tb = annotation(f, 'textbox', [0.1 0.2 0.3 0.4], 'String', 'Hello');");
    EXPECT_NEAR(evalScalar("fl.YData(end)"), 16.0, 1e-12);
    EXPECT_EQ(evalString("tb.String"), "Hello");
    EXPECT_DOUBLE_EQ(evalScalar("tb.Position(3)"), 0.3);
}

TEST_P(GraphicsSceneTest, Phase4DirectSceneExportAndReactiveRollback)
{
    const std::string tag = (engine.backend() == numkit::Engine::Backend::VM) ? "_vm" : "_tw";
    const std::string fSvg = "numkit_phase4_scene" + tag + ".svg";
    // 1. Live GraphicsScene mutation exported directly to SVG without FigureManager mirror
    eval("close all force;"
         "f = figure('Visible', 'off');"
         "ax = axes(f);"
         "h = plot(ax, [1 2 3], [10 20 30]);"
         "h.YData = [100 250 400];"
         "ax.Title.String = 'DirectSceneSVG';"
         "saveas(f, '" + fSvg + "');"
         "svgTxt = fileread('" + fSvg + "');"
         "delete('" + fSvg + "');");
    ASSERT_NE(getVarPtr("svgTxt"), nullptr);
    EXPECT_NE(getVarPtr("svgTxt")->toString().find("DirectSceneSVG"), std::string::npos);
    EXPECT_NE(getVarPtr("svgTxt")->toString().find("400"), std::string::npos);

    // 2. ReactiveSession checkpoints & rolls back GraphicsScene cleanly across hold on ticks
    numkit::StandardEngine rEng;
    numkit::ReactiveSession rs(rEng);
    const char *script =
        "gain = 2;\n"
        "f = figure('Visible', 'off');\n"
        "ax = axes(f);\n"
        "hold(ax, 'on');\n"
        "h = plot(ax, [0 1], [0 gain]);\n";
    ASSERT_TRUE(rs.load(script)) << rs.lastError().c_str();
    EXPECT_DOUBLE_EQ(rEng.eval("numel(ax.Children)").toScalar(), 1.0);
    EXPECT_DOUBLE_EQ(rEng.eval("ax.YLim(2)").toScalar(), 2.0);

    rs.setParam("gain", numkit::Value::scalar(5.0, rEng.allocator()));
    EXPECT_GT(rs.evalDirty(), 0u);
    EXPECT_DOUBLE_EQ(rEng.eval("numel(ax.Children)").toScalar(), 1.0);
    EXPECT_DOUBLE_EQ(rEng.eval("ax.YLim(2)").toScalar(), 5.0);

    rs.setParam("gain", numkit::Value::scalar(12.0, rEng.allocator()));
    EXPECT_GT(rs.evalDirty(), 0u);
    EXPECT_DOUBLE_EQ(rEng.eval("numel(ax.Children)").toScalar(), 1.0);
    EXPECT_DOUBLE_EQ(rEng.eval("ax.YLim(2)").toScalar(), 12.0);
}

TEST_P(GraphicsSceneTest, FieldtestRealWorldGraphicsCompatibility)
{
    // 1. Heterogeneous handle arrays recover concrete element classes on indexing + isprop
    eval("close all force;"
         "f = figure('Visible', 'off');"
         "ax = axes(f);"
         "h1 = plot(ax, [1 2], [3 4], 'b o-');"
         "hold(ax, 'on');"
         "cl = xline(ax, 1.5, '--r');"
         "lg = legend(ax, 'curve');"
         "fk = get(f, 'Children');"
         "ak = get(ax, 'Children');");
    EXPECT_EQ(evalString("class(fk)"), "matlab.graphics.Graphics");
    EXPECT_EQ(evalString("class(fk(1))"), "matlab.graphics.illustration.Legend");
    EXPECT_EQ(evalString("class(fk(2))"), "matlab.graphics.axis.Axes");
    EXPECT_TRUE(evalBool("isprop(fk(2), 'XScale')"));
    EXPECT_EQ(evalString("class(ak)"), "matlab.graphics.Graphics");
    EXPECT_EQ(evalString("class(ak(1))"), "matlab.graphics.chart.decoration.ConstantLine");
    EXPECT_EQ(evalString("class(ak(2))"), "matlab.graphics.chart.primitive.Line");
    EXPECT_TRUE(evalBool("isprop(ak(2), 'XData')"));
    // LineSpec with embedded spaces ('b o-')
    EXPECT_EQ(evalString("h1.LineStyle"), "-");
    EXPECT_EQ(evalString("h1.Marker"), "o");
    EXPECT_DOUBLE_EQ(evalScalar("h1.Color(3)"), 1.0);

    // 2. 4-element RGBA color, ColorBar ylabel & numeric TickLabels, Contour LineColor alias
    eval("h2 = plot(ax, [1 2], [5 6], 'Color', [0.2 0.4 0.6 0.3]);"
         "cb = colorbar(ax);"
         "ylabel(cb, 'Depth (km)');"
         "cb.TickLabels = [-1 -0.5 0 0.5 1];"
         "[~, hc] = contour(ax, peaks(8), 'LineColor', 'r', 'LineWidth', 2);");
    EXPECT_DOUBLE_EQ(evalScalar("numel(h2.Color)"), 3.0);
    EXPECT_NEAR(evalScalar("h2.Color(2)"), 0.4, 1e-12);
    EXPECT_EQ(evalString("cb.Label.String"), "Depth (km)");
    EXPECT_DOUBLE_EQ(evalScalar("numel(cb.TickLabels)"), 5.0);
    EXPECT_EQ(evalString("cb.TickLabels{2}"), "-0.5");
    EXPECT_TRUE(evalBool("isprop(hc, 'LineColor') && isprop(hc, 'EdgeColor')"));
    EXPECT_DOUBLE_EQ(evalScalar("hc.LineColor(1)"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("hc.EdgeColor(1)"), 1.0);

    // 3. bar color char, stairs LineSpec, area basevalue, quiver scale + LineSpec
    eval("f2 = figure('Visible', 'off'); ax2 = axes(f2); hold(ax2, 'on');"
         "hb = bar(ax2, [1 2 3], [4 5 6], 'y');"
         "hs = stairs(ax2, [1 2 3], [4 5 6], '-o');"
         "ha = area(ax2, [1 2 3], [4 5 6], 2);"
         "hq = quiver(ax2, -5, 0, 0, -4, 0, 'b', 'LineWidth', 2);");
    EXPECT_DOUBLE_EQ(evalScalar("hb.FaceColor(1)"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("hb.FaceColor(2)"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("hb.FaceColor(3)"), 0.0);
    EXPECT_EQ(evalString("hs.LineStyle"), "-");
    EXPECT_EQ(evalString("hs.Marker"), "o");
    EXPECT_DOUBLE_EQ(evalScalar("ha.BaseValue"), 2.0);
    EXPECT_EQ(evalString("hq.AutoScale"), "off");
    EXPECT_DOUBLE_EQ(evalScalar("hq.Color(3)"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("hq.LineWidth"), 2.0);

    // 4. datetime coordinates in plot / patch / fill & polar Line ThetaData/RData aliases
    eval("f3 = figure('Visible', 'off'); ax3 = axes(f3);"
         "dt = [datetime(2020,1,1), datetime(2020,6,1), datetime(2020,12,1)];"
         "hdt = plot(ax3, dt, [1 2 3], 'b-');"
         "hold(ax3, 'on');"
         "hf = fill(ax3, [dt(1) dt(2) dt(2) dt(1)], [0 0 3 3], [0.8 0.8 0.8], 'EdgeColor', 'none', 'FaceAlpha', 0.3);"
         "fp = figure('Visible', 'off');"
         "hp = polarplot([0 pi/2 pi], [1 2 3]);");
    EXPECT_DOUBLE_EQ(evalScalar("numel(hdt.XData)"), 3.0);
    EXPECT_GT(evalScalar("hdt.XData(1)"), 737000.0);
    EXPECT_NEAR(evalScalar("hf.FaceColor(1)"), 0.8, 1e-12);
    EXPECT_NEAR(evalScalar("hf.FaceAlpha"), 0.3, 1e-12);
    EXPECT_TRUE(evalBool("isprop(hp, 'ThetaData') && isprop(hp, 'RData')"));
    EXPECT_FALSE(evalBool("isprop(hp, 'XData') || isprop(hp, 'YData')"));
    EXPECT_NEAR(evalScalar("hp.RData(3)"), 3.0, 1e-12);

    // 5. imagesc PNG export (no zQuantized crash), exact isprop, errorbar UData/LData,
    //    contour [v v] dedup, and polarplot replacing empty subplot Axes in place
    eval("f4 = figure('Visible', 'off');"
         "imagesc(eye(4));"
         "print(f4, 'numkit_imagesc_repro.png', '-dpng', '-r72');"
         "if exist('numkit_imagesc_repro.png', 'file'), delete('numkit_imagesc_repro.png'); end;"
         "f5 = figure('Visible', 'off');"
         "subplot(1, 2, 1); plot([1 2], [3 4]);"
         "subplot(1, 2, 2); polarplot([0 pi], [1 2]);"
         "f6 = figure('Visible', 'off'); ax6 = axes(f6); hold(ax6, 'on');"
         "hh = histogram(ax6, [1 2 2 3 4]);"
         "he = errorbar(ax6, [1 2], [3 4], [0.5 0.5]);"
         "[~, hc1] = contour(ax6, peaks(6), [0.5 0.5]);");
    EXPECT_DOUBLE_EQ(evalScalar("numel(f5.Children)"), 2.0);
    EXPECT_EQ(evalString("class(f5.Children(1))"), "matlab.graphics.axis.PolarAxes");
    EXPECT_FALSE(evalBool("isprop(hh, 'Value')"));
    EXPECT_TRUE(evalBool("isprop(hh, 'Values')"));
    EXPECT_TRUE(evalBool("isprop(he, 'UData') && isprop(he, 'LData')"));
    EXPECT_NEAR(evalScalar("he.UData(1)"), 0.5, 1e-12);
    EXPECT_DOUBLE_EQ(evalScalar("numel(hc1.LevelList)"), 1.0);

    // 6. Block A fidelity: 2D Box='on' & ZLim=[-1 1], hold on keeps Box='off',
    //    3D surf sets XGrid/YGrid/ZGrid='on' & Box='off', imagesc exact pixel bounds,
    //    legend mirrors DisplayName, contour auto nice LevelStep & contourf N+1 levels
    eval("fa = figure('Visible', 'off'); axa = axes(fa);"
         "hl1 = plot(axa, [1 2], [3 4]);"
         "hold(axa, 'on'); hl2 = plot(axa, [1 2], [4 3]);"
         "legend(axa, 'Alpha', 'Beta');"
         "fb = figure('Visible', 'off'); axb = axes(fb); hold(axb, 'on'); plot(axb, [1 2], [3 4]);"
         "fc = figure('Visible', 'off'); axc = axes(fc); surf(axc, peaks(6));"
         "fd = figure('Visible', 'off'); axd = axes(fd); imagesc(axd, eye(4));"
         "fe = figure('Visible', 'off'); axe = axes(fe); [~, hca] = contour(axe, peaks(10));"
         "ff = figure('Visible', 'off'); axf = axes(ff); [~, hcf] = contourf(axf, peaks(10), 10);");
    EXPECT_EQ(evalString("axa.Box"), "on");
    EXPECT_DOUBLE_EQ(evalScalar("axa.ZLim(1)"), -1.0);
    EXPECT_DOUBLE_EQ(evalScalar("axa.ZLim(2)"), 1.0);
    EXPECT_EQ(evalString("hl1.DisplayName"), "Alpha");
    EXPECT_EQ(evalString("hl2.DisplayName"), "Beta");
    EXPECT_EQ(evalString("axb.Box"), "off");
    EXPECT_EQ(evalString("axc.Box"), "off");
    EXPECT_EQ(evalString("axc.XGrid"), "on");
    EXPECT_EQ(evalString("axc.YGrid"), "on");
    EXPECT_EQ(evalString("axc.ZGrid"), "on");
    EXPECT_DOUBLE_EQ(evalScalar("axd.XLim(1)"), 0.5);
    EXPECT_DOUBLE_EQ(evalScalar("axd.XLim(2)"), 4.5);
    EXPECT_DOUBLE_EQ(evalScalar("axd.YLim(1)"), 0.5);
    EXPECT_DOUBLE_EQ(evalScalar("axd.YLim(2)"), 4.5);
    EXPECT_DOUBLE_EQ(evalScalar("axe.ZLim(1)"), -1.0);
    EXPECT_DOUBLE_EQ(evalScalar("axe.ZLim(2)"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("hca.LevelStep"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(hca.LevelList)"), 7.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(hcf.LevelList)"), 11.0);
}

TEST_P(GraphicsSceneTest, FieldtestBlockBSecondaryChartsAndSchemas)
{
    // Exact R2025b property counts for the 4 new classes: Light(21), BoxChart(53), Histogram2(45), HeatmapChart(40)
    eval("close all force;"
         "f = figure('Visible', 'off'); ax = axes(f); hold(ax, 'on');"
         "hl = light(ax, 'Position', [1 -5 3]);"
         "hb = boxchart(ax, categorical([1 1 2 2]), [10 20 30 40], 'BoxFaceColor', [0.1 0.6 0.3]);"
         "hh2 = histogram2(ax, [0 0.2 0.8 1], [0 0.3 0.7 1], [2 2], 'Normalization', 'pdf');"
         "f_hm = figure('Visible', 'off');"
         "subplot(2, 1, 1); plot([1 2], [3 4]);"
         "subplot(2, 1, 2); hm = heatmap({'A','B'}, {'X','Y'}, [1 2; 3 4]); title('HM Title');");
    EXPECT_EQ(evalString("class(hl)"), "matlab.graphics.primitive.Light");
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(hl))"), 21.0);
    EXPECT_DOUBLE_EQ(evalScalar("hl.Position(2)"), -5.0);

    EXPECT_EQ(evalString("class(hb)"), "matlab.graphics.chart.primitive.BoxChart");
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(hb))"), 53.0);
    EXPECT_NEAR(evalScalar("hb.BoxFaceColor(2)"), 0.6, 1e-12);

    EXPECT_EQ(evalString("class(hh2)"), "matlab.graphics.chart.primitive.Histogram2");
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(hh2))"), 45.0);
    EXPECT_DOUBLE_EQ(evalScalar("size(hh2.Values, 1)"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("size(hh2.Values, 2)"), 2.0);
    EXPECT_NEAR(evalScalar("hh2.Values(1, 1)"), 2.0, 1e-12);
    EXPECT_NEAR(evalScalar("hh2.Values(2, 2)"), 2.0, 1e-12);

    EXPECT_EQ(evalString("class(hm)"), "matlab.graphics.chart.HeatmapChart");
    EXPECT_DOUBLE_EQ(evalScalar("numel(properties(hm))"), 40.0);
    EXPECT_EQ(evalString("hm.Title"), "HM Title");
    // heatmap replaced empty subplot(2,1,2) in place -> figure has 2 children (Axes + HeatmapChart)
    EXPECT_DOUBLE_EQ(evalScalar("numel(f_hm.Children)"), 2.0);

    // pie creates alternating Patch + Text children; slice creates Surface planes
    eval("fp = figure('Visible', 'off'); axp = axes(fp);"
         "hp = pie(axp, [1 2 3]);"
         "fs = figure('Visible', 'off'); axs = axes(fs);"
         "[X, Y, Z] = meshgrid(-2:1:2, -2:1:2, -2:1:2);"
         "V = X .* exp(-X.^2 - Y.^2 - Z.^2);"
         "hs = slice(axs, X, Y, Z, V, [-1 1], [], [0]);"
         "fc = figure('Visible', 'off'); axc = axes(fc);"
         "[~, hcc] = contour(axc, linspace(-0.115, 0.002, 20)' * ones(1, 20));");
    EXPECT_DOUBLE_EQ(evalScalar("numel(hp)"), 6.0);
    EXPECT_EQ(evalString("hp(1).Type"), "patch");
    EXPECT_EQ(evalString("hp(2).Type"), "text");
    EXPECT_EQ(evalString("hp(2).String"), "17%");
    EXPECT_DOUBLE_EQ(evalScalar("numel(hs)"), 3.0);
    EXPECT_EQ(evalString("hs(1).Type"), "surface");
    EXPECT_DOUBLE_EQ(evalScalar("size(hs(1).XData, 1)"), 5.0);
    EXPECT_DOUBLE_EQ(evalScalar("size(hs(1).XData, 2)"), 5.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(hcc.LevelList)"), 12.0);
}

TEST_P(GraphicsSceneTest, FieldtestRegressionCompatibility)
{
    // 1. subplot command-syntax string code, vector span, and exact reference Position geometry
    eval("f = figure('Visible', 'off');"
         "a1 = subplot('211');"
         "a2 = subplot(2, 1, 2);"
         "p1 = a1.Position; p2 = a2.Position;");
    EXPECT_NEAR(evalScalar("p1(1)"), 0.13, 1e-6);
    EXPECT_NEAR(evalScalar("p1(2)"), 0.5838372093, 1e-6);
    EXPECT_NEAR(evalScalar("p1(3)"), 0.775, 1e-6);
    EXPECT_NEAR(evalScalar("p1(4)"), 0.3411627907, 1e-6);
    EXPECT_NEAR(evalScalar("p2(2)"), 0.11, 1e-6);
    EXPECT_NEAR(evalScalar("p2(4)"), 0.3411627907, 1e-6);
    eval("f2 = figure('Visible', 'off'); a_span = subplot(2, 2, [1 2]); ps = a_span.Position;");
    EXPECT_NEAR(evalScalar("ps(1)"), 0.13, 1e-6);
    EXPECT_NEAR(evalScalar("ps(3)"), 0.775, 1e-6);

    // 2. axis / XLim / YLim with -Inf / Inf allowed; NaN and non-increasing still rejected
    eval("f3 = figure('Visible', 'off'); plot(1:5, 1:5); axis([-inf inf 0 inf]); xl = xlim; yl = ylim;");
    EXPECT_TRUE(std::isinf(evalScalar("xl(1)")) && evalScalar("xl(1)") < 0.0);
    EXPECT_TRUE(std::isinf(evalScalar("xl(2)")) && evalScalar("xl(2)") > 0.0);
    EXPECT_DOUBLE_EQ(evalScalar("yl(1)"), 0.0);
    EXPECT_TRUE(std::isinf(evalScalar("yl(2)")) && evalScalar("yl(2)") > 0.0);
    EXPECT_THROW(eval("xlim([2 1]);"), numkit::Error);
    EXPECT_THROW(eval("xlim([NaN 1]);"), numkit::Error);

    // 3. Full color names as LineSpec, title(legend, ...), title(main, sub), yline case-insensitive NV
    eval("f4 = figure('Visible', 'off');"
         "hl = plot(1:5, 'green');"
         "lg = legend('series', 'Location', 'NE');"
         "title(lg, 'LegTitle');"
         "[tt, ts] = title('Main', 'Sub');"
         "yl = yline(2, '-k', 'linewidth', 1.5);");
    EXPECT_NEAR(evalScalar("hl.Color(2)"), 1.0, 1e-12);
    EXPECT_EQ(evalString("lg.Location"), "northeast");
    EXPECT_EQ(evalString("lg.Title.String"), "LegTitle");
    EXPECT_EQ(evalString("tt.String"), "Main");
    EXPECT_EQ(evalString("ts.String"), "Sub");
    EXPECT_DOUBLE_EQ(evalScalar("yl.LineWidth"), 1.5);
    EXPECT_EQ(evalString("yl.LineStyle"), "-");

    // 4. Legacy 'phong' lighting, XTickLabels alias, logical CData, EraseMode, trailing clims
    eval("f5 = figure('Visible', 'off');"
         "hp = patch([0 1 0], [0 0 1], 'r', 'FaceLighting', 'phong', 'EdgeLighting', 'phong');"
         "ax5 = gca; set(ax5, 'XTickLabels', {'a', 'b'});"
         "f6 = figure('Visible', 'off');"
         "im1 = imagesc(logical([0 1; 1 0]));"
         "set(im1, 'CData', logical([1 0; 0 1]));"
         "f6b = figure('Visible', 'off');"
         "im2 = imagesc([1 2; 3 4], 'EraseMode', 'none', [-1 1]);"
         "cl = clim;");
    EXPECT_EQ(evalString("hp.FaceLighting"), "phong");
    EXPECT_EQ(evalString("hp.EdgeLighting"), "phong");
    EXPECT_DOUBLE_EQ(evalScalar("numel(get(ax5, 'XTickLabel'))"), 2.0);
    EXPECT_EQ(evalString("class(im1.CData)"), "logical");
    EXPECT_DOUBLE_EQ(evalScalar("cl(1)"), -1.0);
    EXPECT_DOUBLE_EQ(evalScalar("cl(2)"), 1.0);

    // 5. annotation textarrow TextEdgeColor, sgtitle scene handle mutation, contour3 LineSpec & ContourMatrix
    eval("f7 = figure('Visible', 'off');"
         "an = annotation(f7, 'textarrow', [0.2 0.3], [0.4 0.5], 'TextEdgeColor', 'none', 'String', {'Peak'});"
         "sgt = sgtitle(f7, 'SuperTitle', 'Color', 'blue');"
         "sgt.FontSize = 20;"
         "[Xg, Yg] = meshgrid(linspace(0, 10, 20), linspace(0, 10, 20));"
         "Zg = Xg + Yg;"
         "[Cm, hc] = contour3(Xg, Yg, Zg, [5 10], 'k', 'LineWidth', 1.5);");
    EXPECT_EQ(evalString("an.EdgeColor"), "none");
    EXPECT_DOUBLE_EQ(evalScalar("sgt.FontSize"), 20.0);
    EXPECT_EQ(evalString("sgt.String"), "SuperTitle");
    EXPECT_DOUBLE_EQ(evalScalar("hc.LineWidth"), 1.5);
    EXPECT_NEAR(evalScalar("hc.EdgeColor(1)"), 0.0, 1e-12);
    EXPECT_DOUBLE_EQ(evalScalar("size(Cm, 1)"), 2.0);
    EXPECT_GT(evalScalar("size(Cm, 2)"), 10.0);

    // 6. Tight hold-on loop exercises O(1) child append & incremental auto-bounds cache
    eval("f8 = figure('Visible', 'off'); ax8 = axes(f8); hold(ax8, 'on');"
         "for k = 1:200, plot(ax8, [k k+1], [0 k]); end;"
         "xl8 = ax8.XLim; yl8 = ax8.YLim; nch8 = numel(ax8.Children);"
         "firstChildY = ax8.Children(1).YData(2); lastChildY = ax8.Children(end).YData(2);");
    EXPECT_DOUBLE_EQ(evalScalar("nch8"), 200.0);
    EXPECT_DOUBLE_EQ(evalScalar("firstChildY"), 200.0); // newest-first Children order preserved
    EXPECT_DOUBLE_EQ(evalScalar("lastChildY"), 1.0);
    EXPECT_LE(evalScalar("xl8(1)"), 1.0);
    EXPECT_GE(evalScalar("xl8(2)"), 201.0);
    EXPECT_GE(evalScalar("yl8(2)"), 200.0);
}

TEST_P(GraphicsSceneTest, PartA200ScriptParityBuiltins)
{
    // 1. Matrix plot3 emits one Line per column; plot(vec, scalar) emits N 1-point lines
    eval("f1 = figure('Visible', 'off'); [Xm, Ym] = meshgrid(1:4, 1:4); Zm = Xm + Ym;"
         "h3 = plot3(Xm, Ym, Zm, 'ko');"
         "f2 = figure('Visible', 'off'); hs = plot([1 2 3 4], 0, 'ro');");
    EXPECT_DOUBLE_EQ(evalScalar("numel(h3)"), 4.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(h3(1).XData)"), 4.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(hs)"), 4.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(hs(1).XData)"), 1.0);

    // 2. hold on preserves XScale/YScale on semilogx; overlapping subplot replaces old axes
    eval("f3 = figure('Visible', 'off'); hold on; semilogx(1:5, 1:5); xs3 = get(gca, 'XScale');"
         "f4 = figure('Visible', 'off'); subplot(3,1,1); subplot(3,1,2); subplot(3,1,3);"
         "subplot(2,1,1); subplot(2,1,2); nax4 = numel(f4.Children);");
    EXPECT_EQ(evalString("xs3"), "linear");
    EXPECT_DOUBLE_EQ(evalScalar("nax4"), 2.0);

    // 3. surfc/meshc emit Surface + Contour pair; vectorized text emits N Text nodes
    eval("f5 = figure('Visible', 'off'); Zp = peaks(6); hsc = surfc(Zp);"
         "f6 = figure('Visible', 'off'); ht = text([1 2 3], [4 5 6], {'a', 'b', 'c'});");
    EXPECT_DOUBLE_EQ(evalScalar("numel(hsc)"), 2.0);
    EXPECT_EQ(evalString("hsc(1).Type"), "surface");
    EXPECT_EQ(evalString("hsc(2).Type"), "contour");
    EXPECT_EQ(evalString("hsc(2).ZLocation"), "zmin");
    EXPECT_DOUBLE_EQ(evalScalar("numel(ht)"), 3.0);
    EXPECT_EQ(evalString("ht(2).String"), "b");

    // 4. imshow, hist (Patch), waterfall (Patch), ribbon (Surfaces), comet3, fplot3, gscatter, rectangle
    eval("f7 = figure('Visible', 'off'); him = imshow(rand(4, 5), []); ax7v = get(gca, 'Visible');"
         "f8 = figure('Visible', 'off'); hist([1 2 2 3 3 3 4], 4); h8c = get(gca, 'Children');"
         "f9 = figure('Visible', 'off'); hwf = waterfall(peaks(4));"
         "f10 = figure('Visible', 'off'); hrb = ribbon(peaks(4));"
         "f11 = figure('Visible', 'off'); comet3(1:5, 1:5, 1:5); h11c = get(gca, 'Children');"
         "f12 = figure('Visible', 'off'); hfp3 = fplot3(@(t)cos(t), @(t)sin(t), @(t)t, [0 2*pi]);"
         "f13 = figure('Visible', 'off'); hgs = gscatter([1 2 3 4], [2 3 4 5], [1 1 2 2]);"
         "f14 = figure('Visible', 'off'); hrc = rectangle('Position', [1 2 3 4], 'LineStyle', '--');");
    EXPECT_EQ(evalString("him.Type"), "image");
    EXPECT_EQ(evalString("ax7v"), "off");
    EXPECT_EQ(evalString("h8c(1).Type"), "patch");
    EXPECT_EQ(evalString("hwf.Type"), "patch");
    EXPECT_DOUBLE_EQ(evalScalar("numel(hrb)"), 4.0);
    EXPECT_EQ(evalString("hrb(1).Type"), "surface");
    EXPECT_DOUBLE_EQ(evalScalar("numel(h11c)"), 3.0);
    EXPECT_EQ(evalString("hfp3.Type"), "parameterizedfunctionline");
    EXPECT_DOUBLE_EQ(evalScalar("numel(hgs)"), 2.0);
    EXPECT_EQ(evalString("hrc.Type"), "rectangle");
    EXPECT_DOUBLE_EQ(evalScalar("hrc.Position(3)"), 3.0);

    // 5. Handle array preallocation with zeros() must not spawn ghost Patch nodes in Axes
    eval("f15 = figure('Visible', 'off'); ax15 = axes(f15); hp = zeros(1, 3);"
         "for k = 1:3, hp(k) = patch('Vertices', [0 0; 1 0; 0 1], 'Faces', [1 2 3]); end;"
         "n15 = numel(ax15.Children);");
    EXPECT_DOUBLE_EQ(evalScalar("n15"), 3.0);
}

TEST_P(GraphicsSceneTest, Phase5DebloatExtraBuiltins)
{
    eval("close all force;"
         "f1 = figure('Visible', 'off'); hc = cdfplot([3 1 4 1 5 9]);"
         "f2 = figure('Visible', 'off'); hq = qqplot([1 2 3 4 5 6]);"
         "f3 = figure('Visible', 'off'); hp = pareto([10 40 25 15]);"
         "f4 = figure('Visible', 'off'); hh = histfit([1 2 2 3 3 3 4 5], 5);"
         "f5 = figure('Visible', 'off'); spy(eye(4)); ydir5 = get(gca, 'YDir');"
         "f6 = figure('Visible', 'off'); hv = violinplot([1 2 3 4 5; 2 3 4 5 6]');"
         "f7 = figure('Visible', 'off'); hb3 = bar3([1 2; 3 4]);"
         "f8 = figure('Visible', 'off'); hgs = geoscatter([10 20], [30 40]); geolimits([0 30], [20 50]); [glat, glon] = geolimits(); bm = geobasemap();"
         "f9 = figure('Visible', 'off'); hsw = swarmchart([1 1 2 2], [3 4 5 6]);"
         "f10 = figure('Visible', 'off'); hcm = confusionchart([5 1; 2 8], {'A', 'B'});"
         "f11 = figure('Visible', 'off'); hfe = feather([1 2], [3 4]);"
         "f12 = figure('Visible', 'off'); hez = ezplot(@(x)sin(x), [0 pi]);"
         "f13 = figure('Visible', 'off'); hfs = fsurf(@(x,y)x.^2 + y.^2, [-1 1 -1 1]); lighting gouraud; material shiny;"
         "f14 = figure('Visible', 'off'); htr = triplot([1 2 3], [0 1 0], [0 0 1]);"
         "f15 = figure('Visible', 'off'); hvo = voronoi([0 1 0 1], [0 0 1 1]);"
         "f16 = figure('Visible', 'off'); hpp = parallelplot([1 2 3; 4 5 6]);"
         "[X3, Y3, Z3] = meshgrid(1:3, 1:3, 1:3); V3 = X3 + Y3 + Z3; fv = isosurface(X3, Y3, Z3, V3, 5.5);"
         "f17 = figure('Visible', 'off'); plot(1:5); daspect([1 2 1]); da = daspect(); xtickangle(45); xa = xtickangle(); xtickformat('%.1f'); xf = xtickformat();"
         "hw = waitbar(0.5, 'Working'); hu = uicontrol('String', 'OK'); drawnow;");

    EXPECT_EQ(evalString("hc.Type"), "stair");
    EXPECT_DOUBLE_EQ(evalScalar("numel(hq)"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(hp)"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(hh)"), 2.0);
    EXPECT_EQ(evalString("ydir5"), "reverse");
    EXPECT_DOUBLE_EQ(evalScalar("numel(hv)"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(hb3)"), 2.0);
    EXPECT_EQ(evalString("hgs.Type"), "scatter");
    EXPECT_DOUBLE_EQ(evalScalar("glat(2)"), 30.0);
    EXPECT_DOUBLE_EQ(evalScalar("glon(2)"), 50.0);
    EXPECT_EQ(evalString("bm"), "streets");
    EXPECT_EQ(evalString("hsw.Type"), "scatter");
    EXPECT_EQ(evalString("hcm.XLabel"), "Predicted Class");
    EXPECT_DOUBLE_EQ(evalScalar("numel(hfe)"), 2.0);
    EXPECT_EQ(evalString("hez.Type"), "line");
    EXPECT_EQ(evalString("hfs.Type"), "surface");
    EXPECT_EQ(evalString("hfs.FaceLighting"), "gouraud");
    EXPECT_EQ(evalString("htr.Type"), "line");
    EXPECT_DOUBLE_EQ(evalScalar("numel(hvo)"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(hpp)"), 2.0);
    EXPECT_GT(evalScalar("size(fv.vertices, 1)"), 0.0);
    EXPECT_GT(evalScalar("size(fv.faces, 1)"), 0.0);
    EXPECT_DOUBLE_EQ(evalScalar("da(2)"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("xa"), 45.0);
    EXPECT_EQ(evalString("xf"), "%.1f");
    EXPECT_EQ(evalString("hw.Type"), "figure");
    EXPECT_EQ(evalString("hu.String"), "OK");
}

TEST_P(GraphicsSceneTest, FieldtestParityFixesColorSurflPrintRgbDatacursorAndTable)
{
    // 1. Bracketed RGB triplet string in Color property
    eval("close all force;"
         "f = figure('Visible', 'off');"
         "h = plot(1:5, 1:5, 'color', '[0, 0.5, 0]');"
         "c = h.Color;");
    EXPECT_DOUBLE_EQ(evalScalar("c(1)"), 0.0);
    EXPECT_DOUBLE_EQ(evalScalar("c(2)"), 0.5);
    EXPECT_DOUBLE_EQ(evalScalar("c(3)"), 0.0);

    // 2. surfl with lighting mode token ('light' / 'cdata') and lighting vector s
    eval("Z = peaks(10);"
         "f2 = figure('Visible', 'off');"
         "hs1 = surfl(Z, 'light');"
         "t1 = hs1.Type;"
         "hs2 = surfl(Z, [-60 30], 'cdata');"
         "t2 = hs2.Type;");
    EXPECT_EQ(evalString("t1"), "surface");
    EXPECT_EQ(evalString("t2"), "surface");

    // 3. print('-RGBImage', '-r0') returns HxWx3 uint8 array without requiring filename
    eval("f3 = figure('Visible', 'off');"
         "scatter([1 2 3], [1 2 3], 20, 'r', 'filled');"
         "rgb = print('-RGBImage', '-r0');");
    EXPECT_EQ(evalString("class(rgb)"), "uint8");
    EXPECT_EQ(evalScalar("ndims(rgb)"), 3.0);
    EXPECT_EQ(evalScalar("size(rgb, 3)"), 3.0);
    EXPECT_GT(evalScalar("size(rgb, 1)"), 16.0);
    EXPECT_GT(evalScalar("size(rgb, 2)"), 16.0);
    // Red scatter points must be preserved in raster export
    EXPECT_GT(evalScalar("nnz((rgb(:,:,1) > 150) & (rgb(:,:,2) < 100) & (rgb(:,:,3) < 100))"), 0.0);

    // 4. datacursormode toggle & struct return
    eval("dcm = datacursormode(f3); datacursormode on;");
    EXPECT_EQ(evalString("dcm.Enable"), "on");

    // 5. sqrtm 2x2 real closed-form fast path accuracy
    eval("M = [16, 8; 8, 16]; R = sqrtm(M); err_sq = max(abs(R*R - M), [], 'all');");
    EXPECT_LT(evalScalar("err_sq"), 1e-13);

    // 5b. pcolor stores C in CData and zeros(size(C)) in ZData
    eval("fpc = figure('Visible', 'off'); hpc = pcolor([1 2; 3 4]);");
    EXPECT_DOUBLE_EQ(evalScalar("max(abs(hpc.ZData(:)))"), 0.0);
    EXPECT_DOUBLE_EQ(evalScalar("hpc.CData(2, 2)"), 4.0);

    // 6. Case-insensitive findall/findobj + empty set() no-op + newplot + axis square on PolarAxes
    eval("f4 = figure('Visible', 'off');"
         "plot(1:4, [1 4 2 3]); xlabel('X'); title('T');"
         "hl = findall(f4, 'type', 'line');"
         "ht = findall(f4, 'type', 'text');"
         "hlg = findall(f4, 'type', 'legend');"
         "set(hl, 'linewidth', 2.5);"
         "lw_hl = hl(1).LineWidth;"
         "set(ht, 'FontSize', 14);"
         "set(hlg, 'FontSize', 14);"
         "set([], 'LineWidth', 2);"
         "cax = newplot; np_mode = get(cax, 'NextPlot');"
         "f5 = figure('Visible', 'off'); polar(0:0.5:3, ones(1,7)); axis square;");
    EXPECT_DOUBLE_EQ(evalScalar("numel(hl)"), 1.0);
    EXPECT_GE(evalScalar("numel(ht)"), 2.0);
    EXPECT_DOUBLE_EQ(evalScalar("numel(hlg)"), 0.0);
    EXPECT_DOUBLE_EQ(evalScalar("lw_hl"), 2.5);
    EXPECT_EQ(evalString("np_mode"), "replace");

    // 7. yyaxis Children returns only objects belonging to the active Y-axis side
    eval("f6 = figure('Visible', 'off'); ax6 = axes(f6);"
         "bar(ax6, [1 2 3]);"
         "n_pre = numel(ax6.Children);"
         "yyaxis(ax6, 'left'); n_left0 = numel(ax6.Children);"
         "yyaxis(ax6, 'right'); n_right0 = numel(ax6.Children);"
         "plot(ax6, [4 5 6]); n_right1 = numel(ax6.Children);"
         "t_right = ax6.Children(1).Type;"
         "yyaxis(ax6, 'left'); n_left1 = numel(ax6.Children);"
         "t_left = ax6.Children(1).Type;"
         "n_all_bar = numel(findall(ax6, 'Type', 'bar'));"
         "n_all_line = numel(findall(ax6, 'Type', 'line'));");
    EXPECT_DOUBLE_EQ(evalScalar("n_pre"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("n_left0"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("n_right0"), 0.0);
    EXPECT_DOUBLE_EQ(evalScalar("n_right1"), 1.0);
    EXPECT_EQ(evalString("t_right"), "line");
    EXPECT_DOUBLE_EQ(evalScalar("n_left1"), 1.0);
    EXPECT_EQ(evalString("t_left"), "bar");
    EXPECT_DOUBLE_EQ(evalScalar("n_all_bar"), 1.0);
    EXPECT_DOUBLE_EQ(evalScalar("n_all_line"), 1.0);
}

TEST_P(GraphicsSceneTest, SpanningSubplotMarkersTexLegendAndPngExport)
{
    const std::string tag = (engine.backend() == numkit::Engine::Backend::VM) ? "vm" : "tw";
    std::string svgFile = "numkit_span_export_" + tag + ".svg";
    std::string pngFile = "numkit_span_export_" + tag + ".png";
    std::string pdfFile = "numkit_span_export_" + tag + ".pdf";
    std::string code =
        "close all force;"
        "f = figure('Visible', 'off', 'Color', 'w', 'Position', [0, 0, 800, 500]);"
        "subplot(2, 2, 1); hold on; grid on; grid minor;"
        "plot([0 1 2], [0 1 0], 'DisplayName', 'CurveA');"
        "plot(1, 1, 'o', 'HandleVisibility', 'off');"
        "xlabel('Lag \\tau, ms'); ylabel('Amp'); title('TopLeft 65^\\circ'); subtitle('SubNote');"
        "legend('Location', 'northeast');"
        "subplot(2, 2, 2); hold on; contour(peaks(8)); title('TopRightContour');"
        "subplot(2, 2, [3, 4]); hold on; grid on;"
        "plot([0 180 360], [-10 0 -10], 'DisplayName', 'Spec');"
        "plot(65, 0, 'ko', 'MarkerFaceColor', [0 0.45 0.74], 'MarkerSize', 7, 'DisplayName', 'Peak');"
        "xlim([0 360]); ylim([-35 2]); set(gca, 'XTick', 0:60:360);"
        "xlabel('Azimuth \\theta, deg'); title('SpanBottom');"
        "legend('Location', 'northeast');"
        "exportgraphics(f, '" + svgFile + "');"
        "exportgraphics(f, '" + pngFile + "', 'Resolution', 96, 'Padding', 'figure');"
        "exportgraphics(f, '" + pdfFile + "');"
        "svgTxt = fileread('" + svgFile + "');"
        "pdfTxt = fileread('" + pdfFile + "');"
        "pngImg = imread('" + pngFile + "');"
        "exportgraphics(f, '" + pngFile + "', 'Resolution', 96);"
        "pngTight = imread('" + pngFile + "');"
        "delete('" + svgFile + "'); delete('" + pngFile + "'); delete('" + pdfFile + "');";
    eval(code);
    ASSERT_NE(getVarPtr("svgTxt"), nullptr);
    const keel::String svg = getVarPtr("svgTxt")->toString();
    EXPECT_NE(svg.find("TopLeft 65\xC2\xB0"), keel::kInvalidIndex);
    EXPECT_NE(svg.find("SubNote"), keel::kInvalidIndex);
    EXPECT_NE(svg.find("TopRightContour"), keel::kInvalidIndex);
    EXPECT_NE(svg.find("SpanBottom"), keel::kInvalidIndex);
    EXPECT_NE(svg.find("Lag \xCF\x84, ms"), keel::kInvalidIndex);
    EXPECT_NE(svg.find("Azimuth \xCE\xB8, deg"), keel::kInvalidIndex);
    EXPECT_NE(svg.find("fill=\"#0073bd\""), keel::kInvalidIndex);
    EXPECT_NE(svg.find("CurveA"), keel::kInvalidIndex);
    EXPECT_NE(svg.find("Peak"), keel::kInvalidIndex);
    // PDF contains rotated ylabel text matrix (Tm) and Bezier circle marker curves (c).
    ASSERT_NE(getVarPtr("pdfTxt"), nullptr);
    const keel::String pdf = getVarPtr("pdfTxt")->toString();
    EXPECT_NE(pdf.find("0 1 -1 0 "), keel::kInvalidIndex);
    EXPECT_NE(pdf.find(" c "), keel::kInvalidIndex);
    // Padding='figure' at 96 dpi preserves exact Figure.Position canvas (800x500);
    // default exportgraphics ('tight') crops outer whitespace cleanly.
    ASSERT_NE(getVarPtr("pngImg"), nullptr);
    EXPECT_EQ(getVarPtr("pngImg")->dims().rows(), 500u);
    EXPECT_EQ(getVarPtr("pngImg")->dims().cols(), 800u);
    ASSERT_NE(getVarPtr("pngTight"), nullptr);
    EXPECT_LT(getVarPtr("pngTight")->dims().rows(), 500u);
    EXPECT_LT(getVarPtr("pngTight")->dims().cols(), 800u);
    EXPECT_GT(getVarPtr("pngTight")->dims().rows(), 380u);
    EXPECT_GT(getVarPtr("pngTight")->dims().cols(), 620u);
}

TEST_P(GraphicsSceneTest, FontSystemParityAndPhysicalInvariants)
{
    // 1. DOM invariants: listfonts, DefaultAxesFont*, multipliers, FontUnits, fontsize, fontname, PolarAxes.
    eval("close all force;"
         "lf = listfonts();"
         "hasHelv = any(strcmpi(lf, 'Helvetica'));"
         "hasTimes = any(strcmpi(lf, 'Times'));"
         "hasCour = any(strcmpi(lf, 'Courier'));"
         "nFonts = numel(lf);");
    EXPECT_GE(evalScalar("nFonts"), 3.0);
    EXPECT_TRUE(evalBool("hasHelv"));
    EXPECT_TRUE(evalBool("hasTimes"));
    EXPECT_TRUE(evalBool("hasCour"));

    eval("f = figure('Visible', 'off', 'Position', [100 100 560 420], "
         "  'DefaultAxesFontName', 'Times', 'DefaultAxesFontSize', 14, "
         "  'DefaultAxesFontWeight', 'bold', 'DefaultAxesFontAngle', 'italic');"
         "ax = axes(f); plot(ax, 1:5);"
         "title(ax, 'T'); subtitle(ax, 'S'); xlabel(ax, 'X'); ylabel(ax, 'Y');"
         "lg = legend(ax, 'a'); cb = colorbar(ax);"
         "t_fs = ax.Title.FontSize; t_fn = ax.Title.FontName; t_fa = ax.Title.FontAngle; t_fw = ax.Title.FontWeight;"
         "xl_fs = ax.XLabel.FontSize; xl_fn = ax.XLabel.FontName; xl_fw = ax.XLabel.FontWeight; xl_fa = ax.XLabel.FontAngle;"
         "lg_fs = lg.FontSize; lg_fn = lg.FontName; lg_fw = lg.FontWeight; lg_fa = lg.FontAngle;"
         "cb_fs = cb.FontSize; cb_fn = cb.FontName; cb_fw = cb.FontWeight; cb_fa = cb.FontAngle;");
    EXPECT_NEAR(evalScalar("t_fs"), 15.4, 1e-6);
    EXPECT_EQ(evalString("t_fn"), "Times");
    EXPECT_EQ(evalString("t_fa"), "italic");
    EXPECT_EQ(evalString("t_fw"), "bold");
    EXPECT_NEAR(evalScalar("xl_fs"), 15.4, 1e-6);
    EXPECT_EQ(evalString("xl_fn"), "Times");
    EXPECT_EQ(evalString("xl_fw"), "bold");
    EXPECT_EQ(evalString("xl_fa"), "italic");
    EXPECT_NEAR(evalScalar("lg_fs"), 12.6, 1e-6);
    EXPECT_EQ(evalString("lg_fn"), "Times");
    EXPECT_EQ(evalString("lg_fw"), "bold");
    EXPECT_EQ(evalString("lg_fa"), "italic");
    EXPECT_NEAR(evalScalar("cb_fs"), 12.6, 1e-6);
    EXPECT_EQ(evalString("cb_fn"), "Times");
    EXPECT_EQ(evalString("cb_fw"), "bold");
    EXPECT_EQ(evalString("cb_fa"), "italic");

    // Multipliers & TitleFontWeight cascade, plus live FontUnits conversion at 96 DPI.
    eval("f2 = figure('Visible', 'off', 'Position', [100 100 560 420]);"
         "ax2 = axes(f2); plot(ax2, 1:5); title(ax2, 'T'); xlabel(ax2, 'X');"
         "ax2.FontSize = 14;"
         "ax2.TitleFontSizeMultiplier = 1.5;"
         "t_m = ax2.Title.FontSize;"
         "ax2.TitleFontWeight = 'normal';"
         "t_w = ax2.Title.FontWeight;"
         "ax2.FontUnits = 'pixels'; fs_px = ax2.FontSize;"
         "ax2.FontUnits = 'inches'; fs_in = ax2.FontSize;"
         "ax2.FontUnits = 'centimeters'; fs_cm = ax2.FontSize;"
         "ax2.FontUnits = 'normalized'; fs_nm = ax2.FontSize;"
         "ax2.FontUnits = 'points'; fs_pt = ax2.FontSize;");
    EXPECT_NEAR(evalScalar("t_m"), 21.0, 1e-6);
    EXPECT_EQ(evalString("t_w"), "normal");
    EXPECT_NEAR(evalScalar("fs_px"), 14.0 * 96.0 / 72.0, 1e-4);
    EXPECT_NEAR(evalScalar("fs_in"), 14.0 / 72.0, 1e-5);
    EXPECT_NEAR(evalScalar("fs_cm"), 14.0 * 2.54 / 72.0, 1e-5);
    EXPECT_NEAR(evalScalar("fs_nm"), 0.054422, 1e-4);
    EXPECT_NEAR(evalScalar("fs_pt"), 14.0, 1e-5);

    // fontsize (scale / increase / decrease / absolute) & fontname ('fixedwidth') & PolarAxes.
    eval("f3 = figure('Visible', 'off');"
         "ax3 = axes(f3); plot(ax3, 1:5); title(ax3, 'T'); xlabel(ax3, 'X');"
         "lg3 = legend(ax3, 's1'); cb3 = colorbar(ax3); tx3 = text(ax3, 2, 2, 'note');"
         "fontsize(f3, 'scale', 1.5);"
         "s1_ax = ax3.FontSize; s1_t = ax3.Title.FontSize; s1_lg = lg3.FontSize; s1_cb = cb3.FontSize; s1_tx = tx3.FontSize;"
         "fontsize(f3, 'increase');"
         "s2_ax = ax3.FontSize; s2_t = ax3.Title.FontSize; s2_lg = lg3.FontSize;"
         "fontsize(f3, 'decrease');"
         "s3_ax = ax3.FontSize; s3_t = ax3.Title.FontSize; s3_lg = lg3.FontSize;"
         "fontsize(f3, 14, 'points');"
         "s4_ax = ax3.FontSize; s4_t = ax3.Title.FontSize; s4_xl = ax3.XLabel.FontSize; s4_lg = lg3.FontSize; s4_tx = tx3.FontSize;"
         "ax3.TitleFontSizeMultiplier = 1.6;"
         "s4_t_after_mult = ax3.Title.FontSize;"
         "ax3.FontSize = 12;"
         "s5_t_after_ax = ax3.Title.FontSize;"
         "fontname(f3, 'fixedwidth');"
         "fn_ax = ax3.FontName; fn_t = ax3.Title.FontName; fn_lg = lg3.FontName; fn_cb = cb3.FontName; fn_tx = tx3.FontName;"
         "f4 = figure('Visible', 'off'); pax = polaraxes(f4); title(pax, 'PT');"
         "pax.FontSize = 14; pax.FontName = 'Courier'; pax.FontAngle = 'italic';"
         "pt_fs = pax.Title.FontSize; pt_fn = pax.Title.FontName; pt_fa = pax.Title.FontAngle;");
    EXPECT_DOUBLE_EQ(evalScalar("s1_ax"), 15.0);
    EXPECT_NEAR(evalScalar("s1_t"), 16.5, 1e-6);
    EXPECT_DOUBLE_EQ(evalScalar("s1_lg"), 14.0);
    EXPECT_DOUBLE_EQ(evalScalar("s1_cb"), 14.0);
    EXPECT_DOUBLE_EQ(evalScalar("s1_tx"), 15.0);
    EXPECT_DOUBLE_EQ(evalScalar("s2_ax"), 17.0);
    EXPECT_NEAR(evalScalar("s2_t"), 18.7, 1e-6);
    EXPECT_DOUBLE_EQ(evalScalar("s2_lg"), 15.0);
    EXPECT_DOUBLE_EQ(evalScalar("s3_ax"), 15.0);
    EXPECT_NEAR(evalScalar("s3_t"), 16.5, 1e-6);
    EXPECT_DOUBLE_EQ(evalScalar("s3_lg"), 14.0);
    EXPECT_DOUBLE_EQ(evalScalar("s4_ax"), 14.0);
    EXPECT_DOUBLE_EQ(evalScalar("s4_t"), 14.0);
    EXPECT_DOUBLE_EQ(evalScalar("s4_xl"), 14.0);
    EXPECT_DOUBLE_EQ(evalScalar("s4_lg"), 14.0);
    EXPECT_DOUBLE_EQ(evalScalar("s4_tx"), 14.0);
    EXPECT_DOUBLE_EQ(evalScalar("s4_t_after_mult"), 14.0); // manual after fontsize(f, 14)
    EXPECT_NEAR(evalScalar("s5_t_after_ax"), 19.2, 1e-6);  // ax.FontSize cascades (12 * 1.6)
    EXPECT_EQ(evalString("fn_ax"), "fixedwidth");
    EXPECT_EQ(evalString("fn_t"), "fixedwidth");
    EXPECT_EQ(evalString("fn_lg"), "fixedwidth");
    EXPECT_EQ(evalString("fn_cb"), "fixedwidth");
    EXPECT_EQ(evalString("fn_tx"), "fixedwidth");
    EXPECT_NEAR(evalScalar("pt_fs"), 15.4, 1e-6);
    EXPECT_EQ(evalString("pt_fn"), "Courier");
    EXPECT_EQ(evalString("pt_fa"), "italic");

    // 2. Physical rasterized PNG invariants: monospace vs proportional, distinct families,
    //    real italic slant geometry, real bold ink mass, and FontSize/FontUnits pixel scaling.
    const std::string tag = (engine.backend() == numkit::Engine::Backend::VM) ? "vm" : "tw";
    auto renderSoloTextPng = [&](const std::string &suffix, const std::string &str,
                                 const std::string &nvProps) -> numkit::Value {
        const std::string fn = "numkit_font_phys_" + tag + "_" + suffix + ".png";
        eval("close all force;"
             "ft = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 360 120]);"
             "axt = axes(ft, 'Position', [0 0 1 1], 'Visible', 'off');"
             "xlim(axt, [0 1]); ylim(axt, [0 1]);"
             "text(axt, 0.08, 0.5, '" + str + "', " + nvProps + ");"
             "exportgraphics(ft, '" + fn + "', 'Resolution', 100);"
             "physImg = imread('" + fn + "');"
             "delete('" + fn + "');");
        return *getVarPtr("physImg");
    };

    struct InkStats {
        keel::usize inkCount = 0;
        keel::f64 inkMass = 0.0;
        keel::usize minX = 100000, maxX = 0, minY = 100000, maxY = 0;
        keel::f64 topCx = 0.0, botCx = 0.0;
    };
    auto analyzeInk = [](const numkit::Value &img) -> InkStats {
        InkStats st;
        const keel::usize rows = img.dims().rows();
        const keel::usize cols = img.dims().cols();
        for (keel::usize r = 0; r < rows; ++r) {
            for (keel::usize c = 0; c < cols; ++c) {
                const keel::f64 g = img.elemAsDouble(r + c * rows);
                if (g < 220.0) {
                    const keel::f64 w = (255.0 - g) / 255.0;
                    ++st.inkCount;
                    st.inkMass += w;
                    if (c < st.minX) st.minX = c;
                    if (c > st.maxX) st.maxX = c;
                    if (r < st.minY) st.minY = r;
                    if (r > st.maxY) st.maxY = r;
                }
            }
        }
        if (st.inkCount > 0 && st.maxY > st.minY) {
            const keel::usize midY = (st.minY + st.maxY) / 2u;
            keel::f64 topSumX = 0.0, topW = 0.0, botSumX = 0.0, botW = 0.0;
            for (keel::usize r = st.minY; r <= st.maxY; ++r) {
                for (keel::usize c = st.minX; c <= st.maxX; ++c) {
                    const keel::f64 g = img.elemAsDouble(r + c * rows);
                    if (g < 220.0) {
                        const keel::f64 w = (255.0 - g) / 255.0;
                        if (r < midY) { topSumX += w * keel::as<keel::f64>(c); topW += w; }
                        else if (r > midY) { botSumX += w * keel::as<keel::f64>(c); botW += w; }
                    }
                }
            }
            if (topW > 0.0) st.topCx = topSumX / topW;
            if (botW > 0.0) st.botCx = botSumX / botW;
        }
        return st;
    };
    auto diffPixels = [](const numkit::Value &a, const numkit::Value &b) -> keel::usize {
        const keel::usize n = keel::min(a.dims().rows() * a.dims().cols(), b.dims().rows() * b.dims().cols());
        keel::usize cnt = 0;
        for (keel::usize k = 0; k < n; ++k) {
            if (keel::abs(a.elemAsDouble(k) - b.elemAsDouble(k)) > 25.0)
                ++cnt;
        }
        return cnt;
    };

    // (a) Monospace vs Proportional widths
    const auto stCourI = analyzeInk(renderSoloTextPng("ci", "iiiiii", "'FontName','Courier','FontSize',22"));
    const auto stCourW = analyzeInk(renderSoloTextPng("cw", "WWWWWW", "'FontName','Courier','FontSize',22"));
    const auto stFixedI = analyzeInk(renderSoloTextPng("fi", "iiiiii", "'FontName','fixedwidth','FontSize',22"));
    const auto stFixedW = analyzeInk(renderSoloTextPng("fw", "WWWWWW", "'FontName','fixedwidth','FontSize',22"));
    const auto stHelvI = analyzeInk(renderSoloTextPng("hi", "iiiiii", "'FontName','Helvetica','FontSize',22"));
    const auto stHelvW = analyzeInk(renderSoloTextPng("hw", "WWWWWW", "'FontName','Helvetica','FontSize',22"));
    const auto stTimesI = analyzeInk(renderSoloTextPng("ti", "iiiiii", "'FontName','Times','FontSize',22"));
    const auto stTimesW = analyzeInk(renderSoloTextPng("tw", "WWWWWW", "'FontName','Times','FontSize',22"));

    ASSERT_GT(stCourI.inkCount, 20u);
    const keel::f64 courSpanI = keel::as<keel::f64>(stCourI.maxX - stCourI.minX);
    const keel::f64 courSpanW = keel::as<keel::f64>(stCourW.maxX - stCourW.minX);
    const keel::f64 fixedSpanI = keel::as<keel::f64>(stFixedI.maxX - stFixedI.minX);
    const keel::f64 fixedSpanW = keel::as<keel::f64>(stFixedW.maxX - stFixedW.minX);
    const keel::f64 helvSpanI = keel::as<keel::f64>(stHelvI.maxX - stHelvI.minX);
    const keel::f64 helvSpanW = keel::as<keel::f64>(stHelvW.maxX - stHelvW.minX);
    const keel::f64 timesSpanI = keel::as<keel::f64>(stTimesI.maxX - stTimesI.minX);
    const keel::f64 timesSpanW = keel::as<keel::f64>(stTimesW.maxX - stTimesW.minX);
    EXPECT_LT(keel::abs(courSpanW - courSpanI), 8.0);
    EXPECT_LT(keel::abs(fixedSpanW - fixedSpanI), 8.0);
    EXPECT_GT(helvSpanW, helvSpanI * 2.2);
    EXPECT_GT(timesSpanW, timesSpanI * 2.0);

    // (b) Pairwise distinct bitmaps for Helvetica, Times, Courier
    const auto imgHelv = renderSoloTextPng("fam_h", "Hamburgers 0123", "'FontName','Helvetica','FontSize',22");
    const auto imgTimes = renderSoloTextPng("fam_t", "Hamburgers 0123", "'FontName','Times','FontSize',22");
    const auto imgCour = renderSoloTextPng("fam_c", "Hamburgers 0123", "'FontName','Courier','FontSize',22");
    EXPECT_GT(diffPixels(imgHelv, imgTimes), 300u);
    EXPECT_GT(diffPixels(imgHelv, imgCour), 300u);
    EXPECT_GT(diffPixels(imgTimes, imgCour), 300u);

    // (c) Italic slant geometry proof on vertical strokes ("IIIIII")
    const auto stNormSlant = analyzeInk(renderSoloTextPng("sl_n", "IIIIII", "'FontName','Helvetica','FontSize',36,'FontAngle','normal'"));
    const auto stItalSlant = analyzeInk(renderSoloTextPng("sl_i", "IIIIII", "'FontName','Helvetica','FontSize',36,'FontAngle','italic'"));
    const auto stTimesItal = analyzeInk(renderSoloTextPng("sl_ti", "IIIIII", "'FontName','Times','FontSize',36,'FontAngle','italic'"));
    const auto stCourItal = analyzeInk(renderSoloTextPng("sl_ci", "IIIIII", "'FontName','Courier','FontSize',36,'FontAngle','italic'"));
    EXPECT_LT(keel::abs(stNormSlant.topCx - stNormSlant.botCx), 0.8);
    EXPECT_GT(stItalSlant.topCx - stItalSlant.botCx, 1.5);
    EXPECT_GT(stTimesItal.topCx - stTimesItal.botCx, 1.5);
    EXPECT_GT(stCourItal.topCx - stCourItal.botCx, 1.5);

    // (d) Bold ink mass proof
    const auto stRegMass = analyzeInk(renderSoloTextPng("wt_n", "Hamburgers", "'FontName','Helvetica','FontSize',26,'FontWeight','normal'"));
    const auto stBoldMass = analyzeInk(renderSoloTextPng("wt_b", "Hamburgers", "'FontName','Helvetica','FontSize',26,'FontWeight','bold'"));
    EXPECT_GT(stBoldMass.inkMass, stRegMass.inkMass * 1.12);

    // (e) FontSize & FontUnits pixel cap-height scaling proof
    const auto stH12 = analyzeInk(renderSoloTextPng("sz_12", "HHHH", "'FontName','Helvetica','FontSize',12,'FontUnits','points'"));
    const auto stH24 = analyzeInk(renderSoloTextPng("sz_24", "HHHH", "'FontName','Helvetica','FontSize',24,'FontUnits','points'"));
    const auto stH32px = analyzeInk(renderSoloTextPng("sz_32px", "HHHH", "'FontName','Helvetica','FontUnits','pixels','FontSize',32"));
    const keel::f64 h12 = keel::as<keel::f64>(stH12.maxY - stH12.minY + 1u);
    const keel::f64 h24 = keel::as<keel::f64>(stH24.maxY - stH24.minY + 1u);
    const keel::f64 h32px = keel::as<keel::f64>(stH32px.maxY - stH32px.minY + 1u);
    EXPECT_GT(h24 / h12, 1.80);
    EXPECT_LT(h24 / h12, 2.25);
    EXPECT_LE(keel::abs(h32px - h24), 2.0);

    // 3. Vector backend font emission (SVG / EPS / PDF)
    const std::string svgFile = "numkit_font_vec_" + tag + ".svg";
    const std::string epsFile = "numkit_font_vec_" + tag + ".eps";
    const std::string pdfFile = "numkit_font_vec_" + tag + ".pdf";
    eval("close all force;"
         "fv = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 600 400]);"
         "plot(1:5, 1:5);"
         "title('TimesBoldItal', 'FontName', 'Times', 'FontWeight', 'bold', 'FontAngle', 'italic');"
         "xlabel('CourierItal', 'FontName', 'Courier', 'FontAngle', 'italic');"
         "exportgraphics(fv, '" + svgFile + "');"
         "exportgraphics(fv, '" + epsFile + "');"
         "exportgraphics(fv, '" + pdfFile + "');"
         "vSvg = fileread('" + svgFile + "');"
         "vEps = fileread('" + epsFile + "');"
         "vPdf = fileread('" + pdfFile + "');"
         "delete('" + svgFile + "'); delete('" + epsFile + "'); delete('" + pdfFile + "');");
    const keel::String vSvg = getVarPtr("vSvg")->toString();
    const keel::String vEps = getVarPtr("vEps")->toString();
    const keel::String vPdf = getVarPtr("vPdf")->toString();
    EXPECT_NE(vSvg.find("font-family=\"Times\""), keel::kInvalidIndex);
    EXPECT_NE(vSvg.find("font-style=\"italic\""), keel::kInvalidIndex);
    EXPECT_NE(vSvg.find("font-weight=\"bold\""), keel::kInvalidIndex);
    EXPECT_NE(vEps.find("/Times-BoldItalic"), keel::kInvalidIndex);
    EXPECT_NE(vEps.find("/Courier-Oblique"), keel::kInvalidIndex);
    EXPECT_NE(vPdf.find("/BaseFont /Times-BoldItalic"), keel::kInvalidIndex);
    EXPECT_NE(vPdf.find("/BaseFont /Courier-Oblique"), keel::kInvalidIndex);
    EXPECT_NE(vPdf.find("/F8 "), keel::kInvalidIndex);
    EXPECT_NE(vPdf.find("/F11 "), keel::kInvalidIndex);
}

TEST_P(GraphicsSceneTest, TextNonOverlap3DAndCustomFonts)
{
    const std::string tag = (engine.backend() == numkit::Engine::Backend::VM) ? "vm" : "tw";
    struct SvgTextBox {
        keel::String text;
        keel::f64 x0 = 0.0, y0 = 0.0, x1 = 0.0, y1 = 0.0;
    };
    auto parseSvgTextBoxes = [](keel::StringRef svg) -> keel::Array<SvgTextBox> {
        keel::Array<SvgTextBox> boxes;
        keel::usize pos = 0;
        while (true) {
            const keel::usize tStart = svg.find("<text ", pos);
            if (tStart == keel::kInvalidIndex) break;
            const keel::usize tagEnd = svg.find('>', tStart);
            if (tagEnd == keel::kInvalidIndex) break;
            const keel::usize closeTag = svg.find("</text>", tagEnd);
            if (closeTag == keel::kInvalidIndex) break;
            const keel::StringRef hdr = svg.substr(tStart, tagEnd - tStart);
            const keel::StringRef body = svg.substr(tagEnd + 1u, closeTag - tagEnd - 1u);
            pos = closeTag + 7u;

            // Skip rotated labels (transform="rotate(...)"): check horizontal labels pairwise.
            if (hdr.find("transform=") != keel::kInvalidIndex)
                continue;
            auto attrNum = [&](keel::StringRef key) -> keel::f64 {
                const keel::usize k = hdr.find(key);
                if (k == keel::kInvalidIndex) return 0.0;
                const keel::usize vStart = k + key.size();
                const keel::usize vEnd = hdr.find('"', vStart);
                if (vEnd == keel::kInvalidIndex) return 0.0;
                keel::f64 val = 0.0;
                const keel::String s = keel::String::from(hdr.substr(vStart, vEnd - vStart));
                std::sscanf(s.c_str(), "%lf", &val);
                return val;
            };
            const keel::f64 x = attrNum(" x=\"");
            const keel::f64 y = attrNum(" y=\"");
            const keel::f64 fs = attrNum("font-size=\"");
            const keel::f64 capH = (fs > 0.0 ? fs : 12.0) * 0.72;
            const keel::f64 estW = keel::max(4.0, keel::as<keel::f64>(body.size()) * (fs > 0.0 ? fs : 12.0) * 0.52);
            SvgTextBox tb;
            tb.text = keel::String::from(body);
            tb.x0 = x;
            tb.x1 = x + estW;
            tb.y0 = y - capH;
            tb.y1 = y;
            boxes.push_back(keel::move(tb));
        }
        return boxes;
    };
    auto assertNoSvgOverlap = [&](keel::StringRef svg, const char *caseName) {
        const auto boxes = parseSvgTextBoxes(svg);
        ASSERT_GE(boxes.size(), 6u) << caseName;
        for (keel::usize i = 0; i < boxes.size(); ++i) {
            for (keel::usize j = i + 1u; j < boxes.size(); ++j) {
                const bool ox = (boxes[i].x0 < boxes[j].x1 - 0.5) && (boxes[j].x0 < boxes[i].x1 - 0.5);
                const bool oy = (boxes[i].y0 < boxes[j].y1 - 0.5) && (boxes[j].y0 < boxes[i].y1 - 0.5);
                EXPECT_FALSE(ox && oy)
                    << caseName << ": text '" << boxes[i].text.c_str() << "' ["
                    << boxes[i].x0 << "," << boxes[i].y0 << "," << boxes[i].x1 << "," << boxes[i].y1
                    << "] overlaps '" << boxes[j].text.c_str() << "' ["
                    << boxes[j].x0 << "," << boxes[j].y0 << "," << boxes[j].x1 << "," << boxes[j].y1 << "]";
            }
        }
    };

    // 1. plot3d_plot3_spiral: zero text-bbox overlaps across all labels (specifically Z '0' vs Y '1').
    const std::string spiralSvg = "numkit_3d_spiral_" + tag + ".svg";
    const std::string surfSvg = "numkit_3d_surf_" + tag + ".svg";
    eval("close all force;"
         "f = figure('Visible', 'off', 'Color', 'w', 'Position', [50, 50, 760, 500]);"
         "t = linspace(0, 6*pi, 400);"
         "plot3(sin(t), cos(t), t, 'LineWidth', 1.6); grid on;"
         "xlabel('sin(t)'); ylabel('cos(t)'); zlabel('t'); title('3D Spiral');"
         "exportgraphics(f, '" + spiralSvg + "');"
         "svgSpiral = fileread('" + spiralSvg + "');"
         "delete('" + spiralSvg + "');"
         "f2 = figure('Visible', 'off', 'Color', 'w', 'Position', [50, 50, 860, 440]);"
         "[X, Y] = meshgrid(linspace(-3, 3, 25)); Z = sin(X) .* cos(Y) * 5;"
         "surf(X, Y, Z); xlabel('X'); ylabel('Y'); zlabel('Z'); title('3D Surf');"
         "exportgraphics(f2, '" + surfSvg + "');"
         "svgSurf = fileread('" + surfSvg + "');"
         "delete('" + surfSvg + "');");

    assertNoSvgOverlap(getVarPtr("svgSpiral")->toString(), "plot3d_plot3_spiral");
    assertNoSvgOverlap(getVarPtr("svgSurf")->toString(), "plot3d_surf_mesh");

    // 2. Large custom-font outside legend shrinks Axes Position enough to prevent overlap.
    eval("close all force;"
         "fl = figure('Visible', 'off', 'Color', 'w', 'Position', [50, 50, 760, 460]);"
         "axl = axes(fl); plot(axl, 1:10, 1:10, 'DisplayName', 'LongSeriesLabel');"
         "lgl = legend(axl, 'Location', 'eastoutside');"
         "posDefault = axl.Position;"
         "lgl.FontSize = 18;"
         "posLarge = axl.Position;");
    EXPECT_LT(evalScalar("posLarge(3)"), evalScalar("posDefault(3)"));
}

TEST_P(GraphicsSceneTest, TiledLayoutPixelInsetAndColorBarLabelParity)
{
    const std::string tag = (engine.backend() == numkit::Engine::Backend::VM) ? "vm" : "tw";
    const std::string svgFile = "numkit_tiled_cb_" + tag + ".svg";

    // 1. 1520x880 3x3 compact layout with title(tl), labels, colorbar, and cb.Label.String
    eval("close all force;"
         "f = figure('Visible', 'off', 'Color', 'w', 'Position', [40 40 1520 880]);"
         "tl = tiledlayout(f, 3, 3, 'TileSpacing', 'compact', 'Padding', 'compact');"
         "title(tl, 'Tiled Super Title', 'FontWeight', 'bold');"
         "for s = 1:9,"
         "  ax = nexttile(tl);"
         "  imagesc(ax, [0 360], [0 180], [0 1; 2 3]);"
         "  set(ax, 'YDir', 'normal', 'CLim', [-25 0]);"
         "  cb = colorbar(ax);"
         "  cb.Label.String = 'dB';"
         "  title(ax, sprintf('Alg %d', s), 'FontSize', 10);"
         "  if s > 6, xlabel(ax, 'Azimuth'); end;"
         "  if mod(s - 1, 3) == 0, ylabel(ax, 'Time'); end;"
         "  if s == 1, ax1 = ax; cb1 = cb; end;"
         "  if s == 2, ax2 = ax; end;"
         "  if s == 4, ax4 = ax; end;"
         "  if s == 7, ax7 = ax; end;"
         "  if s == 9, ax9 = ax; end;"
         "end;"
         "p1 = ax1.Position; p2 = ax2.Position; p4 = ax4.Position; p7 = ax7.Position; p9 = ax9.Position;"
         "cp1 = cb1.Position; tip = tl.InnerPosition; rotV = cb1.Label.Rotation;"
         "exportgraphics(f, '" + svgFile + "');"
         "svgTxt = fileread('" + svgFile + "');"
         "delete('" + svgFile + "');");

    // Verify outer margins & inter-tile gaps match reference pixel insets closely (1520x880 compact):
    // Reference: L=80px (0.0526), R=82.8px, B=45.2px (0.0513), Top=47.7px (0.0542),
    //            gx=110.8px, gy=43.3px, axW~378px, axH~233.5px, cbGap=10.5px, cbW=16.0px.
    EXPECT_NEAR(evalScalar("p1(1) * 1520"), 80.0, 4.0);
    EXPECT_NEAR(evalScalar("p7(2) * 880"), 45.2, 4.0);
    EXPECT_NEAR(evalScalar("(1 - (p1(2) + p1(4))) * 880"), 47.7, 4.0);
    EXPECT_NEAR(evalScalar("(1 - (p9(1) + p9(3))) * 1520"), 82.8, 6.0);
    EXPECT_NEAR(evalScalar("(p2(1) - (p1(1) + p1(3))) * 1520"), 110.8, 8.0);
    EXPECT_NEAR(evalScalar("(p1(2) - (p4(2) + p4(4))) * 880"), 43.3, 3.0);
    EXPECT_NEAR(evalScalar("p1(3) * 1520"), 378.5, 10.0);
    EXPECT_NEAR(evalScalar("p1(4) * 880"), 233.5, 6.0);
    EXPECT_NEAR(evalScalar("(cp1(1) - (p1(1) + p1(3))) * 1520"), 10.5, 0.5);
    EXPECT_NEAR(evalScalar("cp1(3) * 1520"), 16.0, 0.5);
    EXPECT_NEAR(evalScalar("tip(1)"), evalScalar("p1(1)"), 1e-6);
    EXPECT_NEAR(evalScalar("tip(2)"), evalScalar("p7(2)"), 1e-6);
    EXPECT_DOUBLE_EQ(evalScalar("rotV"), 90.0);
    EXPECT_DOUBLE_EQ(evalScalar("cb1.Label.FontSize"), 9.0);

    // ColorBar.Label.String must appear rotated in SVG export.
    ASSERT_NE(getVarPtr("svgTxt"), nullptr);
    const keel::String svg = getVarPtr("svgTxt")->toString();
    EXPECT_NE(svg.find(">dB<"), keel::kInvalidIndex);

    // 1b. Right-edge XTick ('360' at XLim(2)) overhangs into cbGap -> ~21.7px gap,
    //     vertical YTick on [0 180] gets step 20 (10 ticks), and colorbar [-4.5 0] gets step 0.5.
    const std::string svgFile2 = "numkit_tiled_cb2_" + tag + ".svg";
    eval("for k = 1:9,"
         "  axk = tl.Children(k);"
         "  set(axk, 'XLim', [0 360], 'YLim', [0 180], 'XTick', 0:60:360);"
         "end;"
         "clim(ax4, [-4.5 0]);"
         "p1b = ax1.Position; p2b = ax2.Position; p4b = ax4.Position; cp1b = cb1.Position;"
         "ti1 = ax1.TightInset; ti7 = ax7.TightInset; op1 = ax1.OuterPosition;"
         "yt = ax1.YTick; nYt = numel(yt); ytStep = yt(2) - yt(1);"
         "exportgraphics(f, '" + svgFile2 + "');"
         "svgTxt2 = fileread('" + svgFile2 + "');"
         "delete('" + svgFile2 + "');");
    EXPECT_NEAR(evalScalar("(cp1b(1) - (p1b(1) + p1b(3))) * 1520"), 21.7, 1.5);
    EXPECT_NEAR(evalScalar("(p2b(1) - (p1b(1) + p1b(3))) * 1520"), 125.4, 4.0);
    EXPECT_NEAR(evalScalar("p1b(3) * 1520"), 365.0, 5.0);
    EXPECT_NEAR(evalScalar("p1b(4) * 880"), 233.5, 4.0);
    EXPECT_NEAR(evalScalar("ti1(1) * 1520"), 48.7, 4.0);
    EXPECT_NEAR(evalScalar("ti1(2) * 880"), 20.0, 2.0);
    EXPECT_NEAR(evalScalar("ti1(3) * 1520"), 11.0, 2.0);
    EXPECT_NEAR(evalScalar("ti1(4) * 880"), 18.0, 2.0);
    EXPECT_NEAR(evalScalar("ti7(2) * 880"), 39.8, 3.0);
    EXPECT_LT(evalScalar("op1(1)"), evalScalar("p1b(1)"));
    EXPECT_GT(evalScalar("op1(3)"), evalScalar("p1b(3)"));
    EXPECT_GT(evalScalar("op1(4)"), evalScalar("p1b(4)"));
    EXPECT_DOUBLE_EQ(evalScalar("nYt"), 10.0);
    EXPECT_DOUBLE_EQ(evalScalar("ytStep"), 20.0);
    ASSERT_NE(getVarPtr("svgTxt2"), nullptr);
    const keel::String svg2 = getVarPtr("svgTxt2")->toString();
    EXPECT_NE(svg2.find(">-4.5<"), keel::kInvalidIndex);
    EXPECT_NE(svg2.find(">-0.5<"), keel::kInvalidIndex);

    // 1c. Custom ColorBar Ticks / TickLabels / TickDirection propagate to renderer and layout.
    const std::string svgFile3 = "numkit_tiled_cb3_" + tag + ".svg";
    eval("gxBefore = (ax2.Position(1) - (ax1.Position(1) + ax1.Position(3))) * 1520;"
         "cb1.Ticks = [-25, 0];"
         "cb1.TickLabels = {'MinFloor', 'PeakCeiling'};"
         "cb1.TickDirection = 'out';"
         "gxAfter = (ax2.Position(1) - (ax1.Position(1) + ax1.Position(3))) * 1520;"
         "exportgraphics(f, '" + svgFile3 + "');"
         "svgTxt3 = fileread('" + svgFile3 + "');"
         "delete('" + svgFile3 + "');");
    EXPECT_GT(evalScalar("gxAfter"), evalScalar("gxBefore") + 20.0);
    ASSERT_NE(getVarPtr("svgTxt3"), nullptr);
    const keel::String svg3 = getVarPtr("svgTxt3")->toString();
    EXPECT_NE(svg3.find(">MinFloor<"), keel::kInvalidIndex);
    EXPECT_NE(svg3.find(">PeakCeiling<"), keel::kInvalidIndex);

    // 2. Padding/TileSpacing mode ordering: tight > compact > loose tile area, and 'none' has 0 gap.
    eval("f2 = figure('Visible', 'off', 'Position', [0 0 560 420]);"
         "tl2 = tiledlayout(f2, 2, 2, 'Padding', 'loose', 'TileSpacing', 'loose');"
         "a1 = nexttile(tl2); a2 = nexttile(tl2); nexttile(tl2); nexttile(tl2);"
         "wLoose = a1.Position(3);"
         "tl2.Padding = 'compact'; tl2.TileSpacing = 'compact'; wCompact = a1.Position(3);"
         "tl2.Padding = 'tight'; tl2.TileSpacing = 'tight'; wTight = a1.Position(3);"
         "tl2.Padding = 'none'; tl2.TileSpacing = 'none'; gapNone = a2.Position(1) - (a1.Position(1) + a1.Position(3));"
         "cbS = colorbar(a1, 'southoutside'); rotH = cbS.Label.Rotation;");
    EXPECT_GT(evalScalar("wCompact"), evalScalar("wLoose"));
    EXPECT_GT(evalScalar("wTight"), evalScalar("wCompact"));
    EXPECT_NEAR(evalScalar("gapNone"), 0.0, 1e-9);
    EXPECT_DOUBLE_EQ(evalScalar("rotH"), 0.0);

    // 3. Standalone axes with colorbar syncs ColorBar.Position cleanly beside Axes.Position.
    eval("f3 = figure('Visible', 'off', 'Position', [0 0 600 400]);"
         "axS = axes(f3); imagesc(axS, [0 360], [0 180], [0 1; 2 3]);"
         "set(axS, 'XLim', [0 360], 'XTick', 0:60:360);"
         "cbSolo = colorbar(axS); cbSolo.Label.String = 'dB';"
         "sp = axS.Position; scp = cbSolo.Position;");
    EXPECT_NEAR(evalScalar("(scp(1) - (sp(1) + sp(3))) * 600"), 21.7, 2.0);
    EXPECT_NEAR(evalScalar("scp(3) * 600"), 16.0, 0.5);
    EXPECT_NEAR(evalScalar("scp(4)"), evalScalar("sp(4)"), 1e-6);
}

INSTANTIATE_DUAL(GraphicsSceneTest);
