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
using ValveResourceFormat.Renderer.SceneNodes;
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
    int MaxTextureSize,
    bool ForceHighestLod,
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

// These DTOs are instantiated by System.Text.Json through reflection.
#pragma warning disable CA1812
internal sealed record BatchRenderEntry(
    string OutputPath,
    int PixelWidth,
    int PixelHeight,
    float CenterX,
    float CenterY,
    float SpanX,
    float SpanY);

internal sealed record BatchRenderDocument(
    string SchemaVersion,
    List<BatchRenderEntry> Requests);
#pragma warning restore CA1812

internal sealed class DotaOrthographicWindow : GameWindow
{
    private static readonly JsonSerializerOptions ManifestJsonOptions = new()
    {
        WriteIndented = true,
    };

    private readonly IReadOnlyList<ResolvedRender> renderQueue;
    private int renderIndex;
    private ResolvedRender Options => renderQueue[renderIndex];
    private readonly ILoggerFactory loggerFactory;
    private readonly RendererContext rendererContext;
    private ValveResourceFormat.Renderer.Renderer? sceneRenderer;
    private Framebuffer? hdrFramebuffer;
    private Framebuffer? outputFramebuffer;
    private int framebufferWidth;
    private int framebufferHeight;
    private TextRenderer? textRenderer;
    private int renderedFrames;
    private bool captured;
    private int finiteNodeCount;
    private int nonFiniteNodeCount;
    private int suppressedNodeCount;
    private int forcedHighestLodModelCount;
    private int gpuMaxTextureSize;
    private readonly Dictionary<string, int> suppressedLayers = new(StringComparer.Ordinal);
    private readonly List<object> landmarkEntities = [];
    private Vector3 finiteSceneMin = new(float.PositiveInfinity);
    private Vector3 finiteSceneMax = new(float.NegativeInfinity);

    public DotaOrthographicWindow(
        IReadOnlyList<ResolvedRender> renderQueue,
        GameWindowSettings gameWindowSettings,
        NativeWindowSettings nativeWindowSettings)
        : base(gameWindowSettings, nativeWindowSettings)
    {
        if (renderQueue.Count == 0)
        {
            throw new ArgumentException("At least one render request is required.", nameof(renderQueue));
        }

        this.renderQueue = renderQueue;

        loggerFactory = LoggerFactory.Create(builder =>
        {
            builder.AddConsole();
            builder.SetMinimumLevel(LogLevel.Information);
        });
        var logger = loggerFactory.CreateLogger<DotaOrthographicWindow>();

#pragma warning disable CA2000 // Ownership is transferred to RendererContext through GameFileLoader.
        var vpk = new Package();
        vpk.Read(Options.Request.VpkPath);
        var fileLoader = new GameFileLoader(vpk, Options.Request.VpkPath);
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

        gpuMaxTextureSize = GL.GetInteger(GetPName.MaxTextureSize);
        if (Options.Request.MaxTextureSize > gpuMaxTextureSize)
        {
            throw new InvalidOperationException(
                $"Requested texture size {Options.Request.MaxTextureSize} exceeds GPU limit {gpuMaxTextureSize}.");
        }
        rendererContext.MaxTextureSize = Options.Request.MaxTextureSize;

        sceneRenderer = new ValveResourceFormat.Renderer.Renderer(rendererContext);
        textRenderer = new TextRenderer(rendererContext, sceneRenderer.Camera);
        textRenderer.Load();
        PrepareFramebuffers();

        sceneRenderer.Initialize();
        sceneRenderer.MainFramebuffer = hdrFramebuffer;
        sceneRenderer.Postprocess.Load(Options.Request.MsaaSamples);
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

        if (Options.Request.ForceHighestLod)
        {
            FreezeHighestModelLods();
        }

        ExtractLandmarkEntities(loadedMap);
        SuppressNonBasemapLayers();
        sceneRenderer.Scene.FogEnabled = false;
        sceneRenderer.Scene.EnablePvsCulling = false;
        sceneRenderer.Scene.EnableOcclusionCulling = false;
        sceneRenderer.Scene.EnableCompaction = false;
        sceneRenderer.Scene.LightingInfo.EnableDynamicShadows = false;
        // Tile-local frustum queries can drop scene aggregates whose bounds do not
        // cover every fragment they render. That makes the same world pixel differ
        // across overlapping projections. Use one invariant all-scene draw set;
        // the orthographic projection still clips pixels to the requested canvas.
        sceneRenderer.LockedCullFrustum = Frustum.CreateEmpty();
        sceneRenderer.Scene.Initialize();
        sceneRenderer.SkyboxScene?.Initialize();

        MeasureSceneBounds();
        ConfigureRender();

        sceneRenderer.Postprocess.CustomExposure = Options.Request.Exposure;
        sceneRenderer.Postprocess.ColorCorrectionEnabled = false;
        sceneRenderer.Postprocess.DitheringEnabled = false;
        sceneRenderer.Postprocess.BloomEnabled = false;
    }

    private void PrepareFramebuffers()
    {
        if (framebufferWidth == Options.PixelWidth && framebufferHeight == Options.PixelHeight)
        {
            return;
        }

        hdrFramebuffer?.Delete();
        outputFramebuffer?.Delete();

        framebufferWidth = Options.PixelWidth;
        framebufferHeight = Options.PixelHeight;
        ClientSize = new(framebufferWidth, framebufferHeight);
        GL.Viewport(0, 0, framebufferWidth, framebufferHeight);

        hdrFramebuffer = Framebuffer.Prepare(
            "DotaOrthographicHDR",
            framebufferWidth,
            framebufferHeight,
            Options.Request.MsaaSamples,
            new(PixelInternalFormat.Rgba32f, PixelFormat.Rgba, PixelType.Float),
            Framebuffer.DepthAttachmentFormat.Depth32FStencil8);
        hdrFramebuffer.Initialize();
        hdrFramebuffer.CheckStatus_ThrowIfIncomplete();

        outputFramebuffer = Framebuffer.Prepare(
            "DotaOrthographicOutput",
            framebufferWidth,
            framebufferHeight,
            0,
            new(PixelInternalFormat.Rgba8, PixelFormat.Rgba, PixelType.UnsignedByte),
            null);
        outputFramebuffer.Initialize();
        outputFramebuffer.CheckStatus_ThrowIfIncomplete();

        if (sceneRenderer is not null)
        {
            sceneRenderer.MainFramebuffer = hdrFramebuffer;
        }
    }

    private void ConfigureRender()
    {
        if (sceneRenderer is null)
        {
            throw new InvalidOperationException("Scene renderer is unavailable.");
        }

        PrepareFramebuffers();

        sceneRenderer.Camera.SetViewportSize(Options.PixelWidth, Options.PixelHeight);
        sceneRenderer.Camera.SetLocationPitchYaw(
            new Vector3(0f, 0f, Options.Request.CameraZ),
            -MathF.PI / 2f,
            MathF.PI / 2f);
        sceneRenderer.Camera.Roll = 0f;
        sceneRenderer.Camera.SetOrthographicProjection(
            Options.Left,
            Options.Right,
            Options.Bottom,
            Options.Top,
            Options.Request.NearPlane,
            Options.Request.FarPlane);

        rendererContext.Logger.LogInformation(
            "Render {Index}/{Count}: bounds x=[{Left}, {Right}] y=[{Bottom}, {Top}], output={Width}x{Height}",
            renderIndex + 1,
            renderQueue.Count,
            Options.Left,
            Options.Right,
            Options.Bottom,
            Options.Top,
            Options.PixelWidth,
            Options.PixelHeight);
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

    private void FreezeHighestModelLods()
    {
        if (sceneRenderer is null)
        {
            return;
        }

        foreach (var model in sceneRenderer.Scene.AllNodes.OfType<ModelSceneNode>())
        {
            model.SetActiveLod(model.ActiveLod);
            forcedHighestLodModelCount++;
        }

        rendererContext.Logger.LogInformation(
            "Forced the highest populated LOD on {Count} model nodes",
            forcedHighestLodModelCount);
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

        if (e.Width != Options.PixelWidth || e.Height != Options.PixelHeight)
        {
            ClientSize = new(Options.PixelWidth, Options.PixelHeight);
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
        if (!captured && renderedFrames >= Options.Request.WarmupFrames)
        {
            captured = true;
            CaptureOutput();
            if (renderIndex + 1 >= renderQueue.Count)
            {
                Close();
                return;
            }

            renderIndex++;
            renderedFrames = 0;
            captured = false;
            ConfigureRender();
        }
    }

    private unsafe void CaptureOutput()
    {
        var options = Options;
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
            renderingQuality = new
            {
                maxTextureSize = options.Request.MaxTextureSize,
                gpuMaxTextureSize,
                forceHighestLod = options.Request.ForceHighestLod,
                forcedHighestLodModelCount,
                textureMinFilter = "LinearMipmapLinear",
                textureMagFilter = "Linear",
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
                frustumCullingEnabled = false,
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
            outputFramebuffer?.Delete();
            hdrFramebuffer?.Delete();
            sceneRenderer?.Dispose();
            rendererContext.Dispose();
            loggerFactory.Dispose();
        }

        base.Dispose(disposing);
    }
}

internal static class Program
{
    private static readonly JsonSerializerOptions BatchJsonOptions = new()
    {
        PropertyNameCaseInsensitive = true,
    };

    private static int Main(string[] args)
    {
        try
        {
            var requests = ParseArguments(args);
            var resolved = requests.Select(Resolve).ToArray();
            var first = resolved[0];

            var gameWindowSettings = new GameWindowSettings
            {
                UpdateFrequency = 0,
            };
            var nativeWindowSettings = new NativeWindowSettings
            {
                APIVersion = GLEnvironment.RequiredVersion,
                Vsync = VSyncMode.Off,
                ClientSize = new(first.PixelWidth, first.PixelHeight),
                WindowBorder = WindowBorder.Hidden,
                WindowState = WindowState.Normal,
                Title = "Dota Orthographic Render",
                StartVisible = first.Request.ShowWindow,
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
        if (request.MaxTextureSize <= 0)
        {
            throw new ArgumentOutOfRangeException(nameof(request), "Maximum texture size must be positive.");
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

    private static List<RenderRequest> ParseArguments(string[] args)
    {
        var values = new Dictionary<string, string>(StringComparer.Ordinal);
        var showWindow = false;
        var forceHighestLod = false;

        for (var index = 0; index < args.Length; index++)
        {
            var key = args[index];
            if (key == "--show-window")
            {
                showWindow = true;
                continue;
            }
            if (key == "--force-highest-lod")
            {
                forceHighestLod = true;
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

        var vpkPath = Path.GetFullPath(Required("--vpk"));
        var gridNavPath = Path.GetFullPath(Required("--gnv"));
        var cameraZ = FloatOrDefault("--camera-z", 16384f);
        var nearPlane = FloatOrDefault("--near", 1f);
        var farPlane = FloatOrDefault("--far", 65536f);
        var warmupFrames = IntOrDefault("--warmup-frames", 2);
        var exposure = FloatOrDefault("--exposure", 1f);
        var msaaSamples = IntOrDefault("--msaa-samples", 1);
        var maxTextureSize = IntOrDefault("--max-texture-size", 1024);

        RenderRequest CreateRequest(
            string outputPath,
            int? pixelWidth,
            int? pixelHeight,
            float? centerX,
            float? centerY,
            float? spanX,
            float? spanY)
            => new(
                vpkPath,
                gridNavPath,
                Path.GetFullPath(outputPath),
                pixelWidth,
                pixelHeight,
                centerX,
                centerY,
                spanX,
                spanY,
                cameraZ,
                nearPlane,
                farPlane,
                warmupFrames,
                exposure,
                msaaSamples,
                maxTextureSize,
                forceHighestLod,
                showWindow);

        if (!values.TryGetValue("--batch-plan", out var batchPlanValue))
        {
            return
            [
                CreateRequest(
                    Required("--output"),
                    OptionalInt("--pixel-width"),
                    OptionalInt("--pixel-height"),
                    OptionalFloat("--center-x"),
                    OptionalFloat("--center-y"),
                    OptionalFloat("--span-x"),
                    OptionalFloat("--span-y"))
            ];
        }

        if (values.ContainsKey("--output")
            || values.ContainsKey("--pixel-width")
            || values.ContainsKey("--pixel-height")
            || values.ContainsKey("--center-x")
            || values.ContainsKey("--center-y")
            || values.ContainsKey("--span-x")
            || values.ContainsKey("--span-y"))
        {
            throw new ArgumentException(
                "--batch-plan cannot be combined with single-render output, dimensions, center, or span arguments.");
        }

        var batchPlanPath = Path.GetFullPath(batchPlanValue);
        var batch = JsonSerializer.Deserialize<BatchRenderDocument>(
            File.ReadAllText(batchPlanPath),
            BatchJsonOptions)
            ?? throw new InvalidDataException("Batch render plan is empty.");
        if (batch.SchemaVersion != "1.0.0")
        {
            throw new InvalidDataException($"Unsupported batch render schema: {batch.SchemaVersion}");
        }
        if (batch.Requests is null || batch.Requests.Count == 0)
        {
            throw new InvalidDataException("Batch render plan contains no requests.");
        }

        var batchDirectory = Path.GetDirectoryName(batchPlanPath)
            ?? Directory.GetCurrentDirectory();
        var seenOutputs = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var requests = new List<RenderRequest>(batch.Requests.Count);
        foreach (var entry in batch.Requests)
        {
            var outputPath = Path.IsPathRooted(entry.OutputPath)
                ? Path.GetFullPath(entry.OutputPath)
                : Path.GetFullPath(Path.Combine(batchDirectory, entry.OutputPath));
            if (!seenOutputs.Add(outputPath))
            {
                throw new InvalidDataException($"Duplicate batch output: {outputPath}");
            }

            requests.Add(CreateRequest(
                outputPath,
                entry.PixelWidth,
                entry.PixelHeight,
                entry.CenterX,
                entry.CenterY,
                entry.SpanX,
                entry.SpanY));
        }

        return requests;
    }
}
