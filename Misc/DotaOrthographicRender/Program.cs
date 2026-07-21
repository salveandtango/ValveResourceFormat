using System.Globalization;
using System.Numerics;
using System.Security.Cryptography;
using System.Text.Json;
using Microsoft.Extensions.Logging;
using OpenTK.Graphics.OpenGL;
using OpenTK.Windowing.Common;
using OpenTK.Windowing.Desktop;
using SkiaSharp;
using SteamDatabase.ValvePak;
using ValveResourceFormat.IO;
using ValveResourceFormat.MapFormats;
using ValveResourceFormat.Renderer;
using ValveResourceFormat.Renderer.Materials;
using ValveResourceFormat.Renderer.Utils;
using ValveResourceFormat.Renderer.World;
using ValveResourceFormat.Serialization.KeyValues;
using ValveResourceFormat.Utils;

internal sealed record RenderRequest(
    string VpkPath,
    string GridNavPath,
    string OutputPath,
    int? PixelWidth,
    int? PixelHeight,
    float? CenterX,
    float? CenterY,
    float? SpanX,
    float? SpanY,
    float CameraZ,
    float NearPlane,
    float FarPlane,
    int WarmupFrames,
    float Exposure,
    int MsaaSamples,
    bool ShowWindow);

internal sealed record ResolvedRender(
    RenderRequest Request,
    GridNavFile GridNav,
    int PixelWidth,
    int PixelHeight,
    float Left,
    float Right,
    float Bottom,
    float Top)
{
    public float CenterX => (Left + Right) * 0.5f;
    public float CenterY => (Bottom + Top) * 0.5f;
    public float SpanX => Right - Left;
    public float SpanY => Top - Bottom;
}

internal sealed class DotaOrthographicWindow : GameWindow
{
    private static readonly JsonSerializerOptions ManifestJsonOptions = new()
    {
        WriteIndented = true,
    };

    private readonly ResolvedRender options;
    private readonly ILoggerFactory loggerFactory;
    private readonly RendererContext rendererContext;
    private ValveResourceFormat.Renderer.Renderer? sceneRenderer;
    private Framebuffer? hdrFramebuffer;
    private Framebuffer? outputFramebuffer;
    private TextRenderer? textRenderer;
    private int renderedFrames;
    private bool captured;
    private int finiteNodeCount;
    private int nonFiniteNodeCount;
    private int suppressedNodeCount;
    private readonly Dictionary<string, int> suppressedLayers = new(StringComparer.Ordinal);
    private readonly List<object> landmarkEntities = [];
    private Vector3 finiteSceneMin = new(float.PositiveInfinity);
    private Vector3 finiteSceneMax = new(float.NegativeInfinity);

    public DotaOrthographicWindow(
        ResolvedRender options,
        GameWindowSettings gameWindowSettings,
        NativeWindowSettings nativeWindowSettings)
        : base(gameWindowSettings, nativeWindowSettings)
    {
        this.options = options;

        loggerFactory = LoggerFactory.Create(builder =>
        {
            builder.AddConsole();
            builder.SetMinimumLevel(LogLevel.Information);
        });
        var logger = loggerFactory.CreateLogger<DotaOrthographicWindow>();

#pragma warning disable CA2000 // Ownership is transferred to RendererContext through GameFileLoader.
        var vpk = new Package();
        vpk.Read(options.Request.VpkPath);
        var fileLoader = new GameFileLoader(vpk, options.Request.VpkPath);
#pragma warning restore CA2000

        rendererContext = new RendererContext(fileLoader, logger)
        {
            FieldOfView = 75,
        };
    }

    protected override void OnLoad()
    {
        base.OnLoad();

        GLEnvironment.Initialize(rendererContext.Logger);
        GLEnvironment.SetDefaultRenderState();
        GL.Viewport(0, 0, options.PixelWidth, options.PixelHeight);

        sceneRenderer = new ValveResourceFormat.Renderer.Renderer(rendererContext);
        textRenderer = new TextRenderer(rendererContext, sceneRenderer.Camera);
        textRenderer.Load();

        hdrFramebuffer = Framebuffer.Prepare(
            "DotaOrthographicHDR",
            options.PixelWidth,
            options.PixelHeight,
            options.Request.MsaaSamples,
            new(PixelInternalFormat.Rgba32f, PixelFormat.Rgba, PixelType.Float),
            Framebuffer.DepthAttachmentFormat.Depth32FStencil8);
        hdrFramebuffer.Initialize();
        hdrFramebuffer.CheckStatus_ThrowIfIncomplete();

        outputFramebuffer = Framebuffer.Prepare(
            "DotaOrthographicOutput",
            options.PixelWidth,
            options.PixelHeight,
            0,
            new(PixelInternalFormat.Rgba8, PixelFormat.Rgba, PixelType.UnsignedByte),
            null);
        outputFramebuffer.Initialize();
        outputFramebuffer.CheckStatus_ThrowIfIncomplete();

        sceneRenderer.Initialize();
        sceneRenderer.MainFramebuffer = hdrFramebuffer;
        sceneRenderer.Postprocess.Load(hdrFramebuffer.NumSamples);
        sceneRenderer.LoadRendererResources();

        var vpk = rendererContext.FileLoader.CurrentPackage
            ?? throw new InvalidOperationException("The map package was not loaded.");
        if (vpk.Entries is null || !vpk.Entries.TryGetValue("vmap_c", out var vmaps))
        {
            throw new InvalidOperationException("The map VPK contains no vmap_c file.");
        }

        var mapPath = vmaps[0].GetFullPath();
        rendererContext.Logger.LogInformation("Loading {MapPath}", mapPath);
        RenderMaterial.UseDeterministicSortIds = true;
        var loadedMap = WorldLoader.LoadMap(mapPath, sceneRenderer.Scene);
        sceneRenderer.SkyboxScene = loadedMap.SkyboxScene;
        sceneRenderer.Skybox2D = loadedMap.Skybox2D;

        ExtractLandmarkEntities(loadedMap);
        SuppressNonBasemapLayers();
        sceneRenderer.Scene.FogEnabled = false;
        sceneRenderer.Scene.EnablePvsCulling = false;
        sceneRenderer.Scene.EnableOcclusionCulling = false;
        sceneRenderer.Scene.EnableCompaction = false;
        sceneRenderer.Scene.LightingInfo.EnableDynamicShadows = false;
        sceneRenderer.Scene.Initialize();
        sceneRenderer.SkyboxScene?.Initialize();

        MeasureSceneBounds();

        sceneRenderer.Camera.SetViewportSize(options.PixelWidth, options.PixelHeight);
        sceneRenderer.Camera.SetLocationPitchYaw(
            new Vector3(0f, 0f, options.Request.CameraZ),
            -MathF.PI / 2f,
            MathF.PI / 2f);
        sceneRenderer.Camera.Roll = 0f;
        sceneRenderer.Camera.SetOrthographicProjection(
            options.Left,
            options.Right,
            options.Bottom,
            options.Top,
            options.Request.NearPlane,
            options.Request.FarPlane);

        sceneRenderer.Postprocess.CustomExposure = options.Request.Exposure;
        sceneRenderer.Postprocess.ColorCorrectionEnabled = false;
        sceneRenderer.Postprocess.DitheringEnabled = false;
        sceneRenderer.Postprocess.BloomEnabled = false;

        rendererContext.Logger.LogInformation(
            "Orthographic bounds x=[{Left}, {Right}] y=[{Bottom}, {Top}], output={Width}x{Height}",
            options.Left,
            options.Right,
            options.Bottom,
            options.Top,
            options.PixelWidth,
            options.PixelHeight);
    }

    private void ExtractLandmarkEntities(WorldLoader loadedMap)
    {
        foreach (var entity in loadedMap.Entities)
        {
            var className = entity.GetStringProperty("classname");
            if (className is not (
                "npc_dota_tower"
                or "npc_dota_fort"
                or "npc_dota_barracks"
                or "npc_dota_roshan_spawner"
                or "npc_dota_watch_tower"
                or "dota_item_rune_spawner_powerup"
                or "dota_item_rune_spawner_bounty"
                or "ent_dota_fountain"
                or "ent_dota_shop"))
            {
                continue;
            }

            var position = EntityTransformHelper.CalculateTransformationMatrix(entity).Translation;
            landmarkEntities.Add(new
            {
                className,
                targetName = entity.GetStringProperty("targetname"),
                model = entity.GetStringProperty("model"),
                origin = new[] { position.X, position.Y, position.Z },
            });
        }

        landmarkEntities.Sort((left, right) => string.CompareOrdinal(
            JsonSerializer.Serialize(left),
            JsonSerializer.Serialize(right)));
        rendererContext.Logger.LogInformation(
            "Collected {Count} current-map landmark entities",
            landmarkEntities.Count);
    }

    private void SuppressNonBasemapLayers()
    {
        if (sceneRenderer is null)
        {
            return;
        }

        foreach (var node in sceneRenderer.Scene.AllNodes)
        {
            if (node.LayerName is not ("Tool Entities" or "Entity Connections" or "Particles"))
            {
                continue;
            }

            node.LayerEnabled = false;
            suppressedNodeCount++;
            suppressedLayers[node.LayerName] =
                suppressedLayers.GetValueOrDefault(node.LayerName) + 1;
        }

        rendererContext.Logger.LogInformation(
            "Suppressed {Count} non-basemap nodes across layers: {Layers}",
            suppressedNodeCount,
            string.Join(
                ", ",
                suppressedLayers
                    .OrderBy(pair => pair.Key, StringComparer.Ordinal)
                    .Select(pair => $"{pair.Key}={pair.Value}")));
    }

    private void MeasureSceneBounds()
    {
        if (sceneRenderer is null)
        {
            return;
        }

        foreach (var node in sceneRenderer.Scene.AllNodes)
        {
            var min = node.BoundingBox.Min;
            var max = node.BoundingBox.Max;
            if (IsFinite(min) && IsFinite(max))
            {
                finiteNodeCount++;
                finiteSceneMin = Vector3.Min(finiteSceneMin, min);
                finiteSceneMax = Vector3.Max(finiteSceneMax, max);
            }
            else
            {
                nonFiniteNodeCount++;
            }
        }
    }

    private static bool IsFinite(Vector3 value)
        => float.IsFinite(value.X) && float.IsFinite(value.Y) && float.IsFinite(value.Z);

    protected override void OnResize(ResizeEventArgs e)
    {
        base.OnResize(e);

        if (e.Width != options.PixelWidth || e.Height != options.PixelHeight)
        {
            ClientSize = new(options.PixelWidth, options.PixelHeight);
            return;
        }

        GL.Viewport(0, 0, e.Width, e.Height);
    }

    protected override void OnRenderFrame(FrameEventArgs args)
    {
        base.OnRenderFrame(args);

        if (sceneRenderer is null
            || hdrFramebuffer is null
            || outputFramebuffer is null
            || textRenderer is null)
        {
            return;
        }

        var updateContext = new Scene.UpdateContext
        {
            Camera = sceneRenderer.Camera,
            TextRenderer = textRenderer,
            Timestep = 0f,
        };
        sceneRenderer.Update(updateContext);

        GL.Clear(ClearBufferMask.ColorBufferBit | ClearBufferMask.DepthBufferBit);
        sceneRenderer.Render(hdrFramebuffer);
        sceneRenderer.PostprocessRender(hdrFramebuffer, outputFramebuffer, flipY: false);
        GL.Finish();

        renderedFrames++;
        if (!captured && renderedFrames >= options.Request.WarmupFrames)
        {
            captured = true;
            CaptureOutput();
            Close();
        }
    }

    private unsafe void CaptureOutput()
    {
        if (outputFramebuffer is null)
        {
            throw new InvalidOperationException("Output framebuffer is unavailable.");
        }

        var outputDirectory = Path.GetDirectoryName(options.Request.OutputPath);
        if (!string.IsNullOrEmpty(outputDirectory))
        {
            Directory.CreateDirectory(outputDirectory);
        }

        using var source = new SKBitmap(
            options.PixelWidth,
            options.PixelHeight,
            SKColorType.Bgra8888,
            SKAlphaType.Opaque);
        outputFramebuffer.Bind(FramebufferTarget.ReadFramebuffer);
        GL.ReadBuffer(ReadBufferMode.ColorAttachment0);
        GL.ReadPixels(
            0,
            0,
            options.PixelWidth,
            options.PixelHeight,
            PixelFormat.Bgra,
            PixelType.UnsignedByte,
            source.GetPixels());

        using var flipped = new SKBitmap(
            options.PixelWidth,
            options.PixelHeight,
            SKColorType.Bgra8888,
            SKAlphaType.Opaque);
        using (var canvas = new SKCanvas(flipped))
        {
            canvas.Translate(0, options.PixelHeight);
            canvas.Scale(1, -1);
            canvas.DrawBitmap(source, 0, 0);
        }

        using (var image = SKImage.FromBitmap(flipped))
        using (var encoded = image.Encode(SKEncodedImageFormat.Png, 100))
        using (var output = File.Create(options.Request.OutputPath))
        {
            encoded.SaveTo(output);
        }

        var pixels = new ReadOnlySpan<uint>(
            (void*)flipped.GetPixels(),
            checked(options.PixelWidth * options.PixelHeight));
        var nonBlackPixels = 0L;
        foreach (var pixel in pixels)
        {
            if ((pixel & 0x00FFFFFFu) != 0)
            {
                nonBlackPixels++;
            }
        }

        var manifestPath = options.Request.OutputPath + ".json";
        var unitsPerPixelX = options.SpanX / options.PixelWidth;
        var unitsPerPixelY = options.SpanY / options.PixelHeight;
        var manifest = new
        {
            schemaVersion = "1.0.0",
            route = "vrf-strict-orthographic-canonical-canvas-v1",
            image = new
            {
                path = Path.GetFullPath(options.Request.OutputPath),
                width = options.PixelWidth,
                height = options.PixelHeight,
                sha256 = HashFile(options.Request.OutputPath),
                nonBlackPixels,
                totalPixels = (long)options.PixelWidth * options.PixelHeight,
            },
            inputs = new
            {
                vpk = new
                {
                    path = Path.GetFullPath(options.Request.VpkPath),
                    sha256 = HashFile(options.Request.VpkPath),
                },
                gridNav = new
                {
                    path = Path.GetFullPath(options.Request.GridNavPath),
                    sha256 = HashFile(options.Request.GridNavPath),
                    edgeSize = options.GridNav.EdgeSize,
                    offsetX = options.GridNav.OffsetX,
                    offsetY = options.GridNav.OffsetY,
                    width = options.GridNav.Width,
                    height = options.GridNav.Height,
                    minX = options.GridNav.MinX,
                    minY = options.GridNav.MinY,
                    maxX = options.GridNav.MaxX,
                    maxY = options.GridNav.MaxY,
                },
            },
            camera = new
            {
                projection = "orthographic-reverse-z",
                position = new[] { 0f, 0f, options.Request.CameraZ },
                projectionWindowCenter = new[] { options.CenterX, options.CenterY },
                pitchRadians = -MathF.PI / 2f,
                yawRadians = MathF.PI / 2f,
                rollRadians = 0f,
                near = options.Request.NearPlane,
                far = options.Request.FarPlane,
                exposure = options.Request.Exposure,
                ditheringEnabled = false,
                bloomEnabled = false,
                deterministicMaterialSortIds = true,
                msaaSamples = options.Request.MsaaSamples,
                hdrColorFormat = "RGBA32F",
                warmupFrames = options.Request.WarmupFrames,
                fixedTimestep = 0f,
            },
            worldBounds = new
            {
                left = options.Left,
                right = options.Right,
                bottom = options.Bottom,
                top = options.Top,
                unitsPerPixelX,
                unitsPerPixelY,
            },
            worldToPixel = new
            {
                pixelX = "(worldX - left) / unitsPerPixelX",
                pixelY = "(top - worldY) / unitsPerPixelY",
                scaleX = 1f / unitsPerPixelX,
                scaleY = -1f / unitsPerPixelY,
                translateX = -options.Left / unitsPerPixelX,
                translateY = options.Top / unitsPerPixelY,
            },
            scene = new
            {
                finiteNodeCount,
                nonFiniteNodeCount,
                suppressedNodeCount,
                suppressedLayers,
                finiteBoundsMin = new[] { finiteSceneMin.X, finiteSceneMin.Y, finiteSceneMin.Z },
                finiteBoundsMax = new[] { finiteSceneMax.X, finiteSceneMax.Y, finiteSceneMax.Z },
                fogEnabled = false,
                dynamicShadowsEnabled = false,
                pvsCullingEnabled = false,
                occlusionCullingEnabled = false,
                compactionEnabled = false,
            },
            landmarkEntities,
        };

        File.WriteAllText(
            manifestPath,
            JsonSerializer.Serialize(manifest, ManifestJsonOptions));

        Console.WriteLine($"Wrote {options.Request.OutputPath}");
        Console.WriteLine($"Wrote {manifestPath}");
    }

    private static string HashFile(string path)
    {
        using var stream = File.OpenRead(path);
        return Convert.ToHexString(SHA256.HashData(stream));
    }

    protected override void Dispose(bool disposing)
    {
        if (disposing)
        {
            sceneRenderer?.Dispose();
            rendererContext.Dispose();
            loggerFactory.Dispose();
        }

        base.Dispose(disposing);
    }
}

internal static class Program
{
    private static int Main(string[] args)
    {
        try
        {
            var request = ParseArguments(args);
            var resolved = Resolve(request);

            var gameWindowSettings = new GameWindowSettings
            {
                UpdateFrequency = 0,
            };
            var nativeWindowSettings = new NativeWindowSettings
            {
                APIVersion = GLEnvironment.RequiredVersion,
                Vsync = VSyncMode.Off,
                ClientSize = new(resolved.PixelWidth, resolved.PixelHeight),
                WindowBorder = WindowBorder.Hidden,
                WindowState = WindowState.Normal,
                Title = "Dota Orthographic Render",
                StartVisible = request.ShowWindow,
                Flags = ContextFlags.ForwardCompatible,
                Profile = ContextProfile.Core,
            };

            using var window = new DotaOrthographicWindow(
                resolved,
                gameWindowSettings,
                nativeWindowSettings);
            window.Run();
            return 0;
        }
        catch (Exception exception)
        {
            Console.Error.WriteLine(exception);
            return 1;
        }
    }

    private static ResolvedRender Resolve(RenderRequest request)
    {
        if (!File.Exists(request.VpkPath))
        {
            throw new FileNotFoundException("Map VPK not found.", request.VpkPath);
        }
        if (!File.Exists(request.GridNavPath))
        {
            throw new FileNotFoundException("GridNav file not found.", request.GridNavPath);
        }
        if (File.Exists(request.OutputPath))
        {
            throw new IOException($"Refusing to overwrite existing output: {request.OutputPath}");
        }

        var gridNav = new GridNavFile();
        gridNav.Read(request.GridNavPath);

        var hasExplicitBounds = request.CenterX.HasValue
            || request.CenterY.HasValue
            || request.SpanX.HasValue
            || request.SpanY.HasValue;
        if (hasExplicitBounds
            && (!request.CenterX.HasValue
                || !request.CenterY.HasValue
                || !request.SpanX.HasValue
                || !request.SpanY.HasValue))
        {
            throw new ArgumentException(
                "--center-x, --center-y, --span-x, and --span-y must be supplied together.");
        }

        float left;
        float right;
        float bottom;
        float top;
        if (hasExplicitBounds)
        {
            if (request.SpanX <= 0 || request.SpanY <= 0)
            {
                throw new ArgumentOutOfRangeException(nameof(request), "World spans must be positive.");
            }

            left = request.CenterX!.Value - request.SpanX!.Value * 0.5f;
            right = request.CenterX.Value + request.SpanX.Value * 0.5f;
            bottom = request.CenterY!.Value - request.SpanY!.Value * 0.5f;
            top = request.CenterY.Value + request.SpanY.Value * 0.5f;
        }
        else
        {
            left = gridNav.MinX * gridNav.EdgeSize;
            right = (gridNav.MaxX + 1) * gridNav.EdgeSize;
            bottom = gridNav.MinY * gridNav.EdgeSize;
            top = (gridNav.MaxY + 1) * gridNav.EdgeSize;
        }

        if (request.PixelWidth.HasValue != request.PixelHeight.HasValue)
        {
            throw new ArgumentException("--pixel-width and --pixel-height must be supplied together.");
        }
        var pixelWidth = request.PixelWidth ?? checked(gridNav.Width * 4);
        var pixelHeight = request.PixelHeight ?? checked(gridNav.Height * 4);
        if (pixelWidth <= 0 || pixelHeight <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(request), "Pixel dimensions must be positive.");
        }
        if (request.MsaaSamples <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(request), "MSAA samples must be positive.");
        }

        return new ResolvedRender(
            request,
            gridNav,
            pixelWidth,
            pixelHeight,
            left,
            right,
            bottom,
            top);
    }

    private static RenderRequest ParseArguments(string[] args)
    {
        var values = new Dictionary<string, string>(StringComparer.Ordinal);
        var showWindow = false;

        for (var index = 0; index < args.Length; index++)
        {
            var key = args[index];
            if (key == "--show-window")
            {
                showWindow = true;
                continue;
            }
            if (!key.StartsWith("--", StringComparison.Ordinal))
            {
                throw new ArgumentException($"Unexpected argument: {key}");
            }
            if (index + 1 >= args.Length)
            {
                throw new ArgumentException($"Missing value for {key}");
            }
            values[key] = args[++index];
        }

        string Required(string key)
            => values.TryGetValue(key, out var value)
                ? value
                : throw new ArgumentException($"Missing required argument {key}");

        int? OptionalInt(string key)
            => values.TryGetValue(key, out var value)
                ? int.Parse(value, NumberStyles.Integer, CultureInfo.InvariantCulture)
                : null;

        float? OptionalFloat(string key)
            => values.TryGetValue(key, out var value)
                ? float.Parse(value, NumberStyles.Float, CultureInfo.InvariantCulture)
                : null;

        float FloatOrDefault(string key, float defaultValue)
            => OptionalFloat(key) ?? defaultValue;

        int IntOrDefault(string key, int defaultValue)
            => OptionalInt(key) ?? defaultValue;

        return new RenderRequest(
            Path.GetFullPath(Required("--vpk")),
            Path.GetFullPath(Required("--gnv")),
            Path.GetFullPath(Required("--output")),
            OptionalInt("--pixel-width"),
            OptionalInt("--pixel-height"),
            OptionalFloat("--center-x"),
            OptionalFloat("--center-y"),
            OptionalFloat("--span-x"),
            OptionalFloat("--span-y"),
            FloatOrDefault("--camera-z", 16384f),
            FloatOrDefault("--near", 1f),
            FloatOrDefault("--far", 65536f),
            IntOrDefault("--warmup-frames", 2),
            FloatOrDefault("--exposure", 1f),
            IntOrDefault("--msaa-samples", 1),
            showWindow);
    }
}
