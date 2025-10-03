// Ingestion.cs - Ingestão de Documentos para Protocolos Clínicos
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using Microsoft.SemanticKernel;
using Microsoft.SemanticKernel.Memory;
using Microsoft.SemanticKernel.Connectors.AzureAISearch;
using Microsoft.SemanticKernel.Connectors.OpenAI;
using iText.Kernel.Pdf;
using iText.Kernel.Pdf.Canvas.Parser;
using System.Text.Json;

namespace PharmaChain.DocumentIngestion;

public class Program
{
    private static readonly string DataDirectory = @"C:\PharmaChain\data\pdfs";
    private static readonly string ConfigPath = "appsettings.json";

    public static async Task Main(string[] args)
    {
        var host = CreateHost();
        var ingestionService = host.Services.GetRequiredService<IDocumentIngestionService>();

        Console.WriteLine("[INFO] Iniciando ingestão de protocolos clínicos...");

        try
        {
            await ingestionService.IngestDocumentsAsync(DataDirectory);
            Console.WriteLine("[OK] Ingestão concluída com sucesso!");
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[ERROR] Erro durante ingestão: {ex.Message}");
        }
    }

    private static IHost CreateHost()
    {
        return Host.CreateDefaultBuilder()
            .ConfigureServices((context, services) =>
            {
                var configuration = context.Configuration;

                // Configuração do Semantic Kernel
                var kernelBuilder = Kernel.CreateBuilder()
                    .AddAzureOpenAIChatCompletion(
                        configuration["AzureOpenAI:ChatModelId"]!,
                        configuration["AzureOpenAI:Endpoint"]!,
                        configuration["AzureOpenAI:ApiKey"]!)
                    .AddAzureOpenAITextEmbedding(
                        configuration["AzureOpenAI:EmbeddingModelId"]!,
                        configuration["AzureOpenAI:Endpoint"]!,
                        configuration["AzureOpenAI:ApiKey"]!);

                services.AddSingleton(kernelBuilder.Build());

                // Configuração da Memória com Azure AI Search
                var memoryBuilder = new MemoryBuilder()
                    .WithAzureOpenAITextEmbeddingGeneration(
                        configuration["AzureOpenAI:EmbeddingModelId"]!,
                        configuration["AzureOpenAI:Endpoint"]!,
                        configuration["AzureOpenAI:ApiKey"]!)
                    .WithAzureAISearchMemoryStore(
                        configuration["AzureAISearch:Endpoint"]!,
                        configuration["AzureAISearch:ApiKey"]!);

                services.AddSingleton<ISemanticTextMemory>(memoryBuilder.Build());

                // Serviços personalizados
                services.AddScoped<IDocumentLoader, DocumentLoader>();
                services.AddScoped<ITextSplitter, SemanticTextSplitter>();
                services.AddScoped<IDocumentIngestionService, DocumentIngestionService>();
            })
            .Build();
    }
}

// Interfaces
public interface IDocumentLoader
{
    Task<List<Document>> LoadDocumentsAsync(string directory);
}

public interface ITextSplitter
{
    Task<List<DocumentChunk>> SplitDocumentAsync(Document document);
}

public interface IDocumentIngestionService
{
    Task IngestDocumentsAsync(string directory);
}

// Modelos
public class Document
{
    public string Id { get; set; } = Guid.NewGuid().ToString();
    public string FilePath { get; set; } = string.Empty;
    public string Content { get; set; } = string.Empty;
    public string Title { get; set; } = string.Empty;
    public DocumentType Type { get; set; }
    public Dictionary<string, object> Metadata { get; set; } = new();
    public DateTime CreatedAt { get; set; } = DateTime.UtcNow;
}

public class DocumentChunk
{
    public string Id { get; set; } = Guid.NewGuid().ToString();
    public string DocumentId { get; set; } = string.Empty;
    public string Content { get; set; } = string.Empty;
    public int ChunkIndex { get; set; }
    public Dictionary<string, object> Metadata { get; set; } = new();
}

public enum DocumentType
{
    Protocol,
    Guideline,
    Medication,
    Reference,
    Research
}

// Implementação do Carregador de Documentos
public class DocumentLoader : IDocumentLoader
{
    private readonly ILogger<DocumentLoader> _logger;

    public DocumentLoader(ILogger<DocumentLoader> logger)
    {
        _logger = logger;
    }

    public async Task<List<Document>> LoadDocumentsAsync(string directory)
    {
        var documents = new List<Document>();

        if (!Directory.Exists(directory))
        {
            _logger.LogWarning("Diretório não encontrado: {Directory}", directory);
            return documents;
        }

        var files = Directory.GetFiles(directory, "*.*", SearchOption.AllDirectories)
            .Where(f => IsSupportedFile(f))
            .ToArray();

        _logger.LogInformation("Encontrados {Count} arquivos para processar", files.Length);

        foreach (var filePath in files)
        {
            try
            {
                var document = await LoadDocumentAsync(filePath);
                if (document != null)
                {
                    documents.Add(document);
                    _logger.LogInformation("Carregado: {FileName}", Path.GetFileName(filePath));
                }
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "Erro ao carregar arquivo: {FilePath}", filePath);
            }
        }

        return documents;
    }

    private async Task<Document?> LoadDocumentAsync(string filePath)
    {
        var extension = Path.GetExtension(filePath).ToLower();
        var fileName = Path.GetFileNameWithoutExtension(filePath);

        var document = new Document
        {
            FilePath = filePath,
            Title = fileName,
            Type = DetermineDocumentType(fileName),
            Metadata = new Dictionary<string, object>
            {
                ["source"] = filePath,
                ["file_type"] = extension,
                ["file_size"] = new FileInfo(filePath).Length,
                ["ingestion_date"] = DateTime.UtcNow
            }
        };

        document.Content = extension switch
        {
            ".pdf" => await ExtractPdfTextAsync(filePath),
            ".txt" => await File.ReadAllTextAsync(filePath),
            ".md" => await File.ReadAllTextAsync(filePath),
            _ => throw new NotSupportedException($"Tipo de arquivo não suportado: {extension}")
        };

        return string.IsNullOrWhiteSpace(document.Content) ? null : document;
    }

    private async Task<string> ExtractPdfTextAsync(string filePath)
    {
        using var reader = new PdfReader(filePath);
        using var pdfDoc = new PdfDocument(reader);

        var text = string.Empty;
        for (int i = 1; i <= pdfDoc.GetNumberOfPages(); i++)
        {
            var page = pdfDoc.GetPage(i);
            text += PdfTextExtractor.GetTextFromPage(page);
        }

        return text;
    }

    private DocumentType DetermineDocumentType(string fileName)
    {
        var lowerFileName = fileName.ToLower();

        if (lowerFileName.Contains("protocolo") || lowerFileName.Contains("protocol"))
            return DocumentType.Protocol;
        if (lowerFileName.Contains("diretriz") || lowerFileName.Contains("guideline"))
            return DocumentType.Guideline;
        if (lowerFileName.Contains("medicamento") || lowerFileName.Contains("medication"))
            return DocumentType.Medication;
        if (lowerFileName.Contains("pesquisa") || lowerFileName.Contains("research"))
            return DocumentType.Research;

        return DocumentType.Reference;
    }

    private bool IsSupportedFile(string filePath)
    {
        var extension = Path.GetExtension(filePath).ToLower();
        return extension is ".pdf" or ".txt" or ".md";
    }
}

// Implementação do Divisor de Texto Semântico
public class SemanticTextSplitter : ITextSplitter
{
    private readonly Kernel _kernel;
    private readonly ILogger<SemanticTextSplitter> _logger;

    public SemanticTextSplitter(Kernel kernel, ILogger<SemanticTextSplitter> logger)
    {
        _kernel = kernel;
        _logger = logger;
    }

    public async Task<List<DocumentChunk>> SplitDocumentAsync(Document document)
    {
        var chunks = new List<DocumentChunk>();

        // Primeiro, divide por seções naturais (títulos, parágrafos)
        var sections = SplitIntoSections(document.Content);

        int chunkIndex = 0;
        foreach (var section in sections)
        {
            if (section.Length > 2000) // Se muito grande, divide recursivamente
            {
                var subChunks = await SplitLargeSectionAsync(section, document.Id, chunkIndex);
                chunks.AddRange(subChunks);
                chunkIndex += subChunks.Count;
            }
            else if (section.Length > 100) // Ignora chunks muito pequenos
            {
                chunks.Add(new DocumentChunk
                {
                    DocumentId = document.Id,
                    Content = section.Trim(),
                    ChunkIndex = chunkIndex++,
                    Metadata = new Dictionary<string, object>
                    {
                        ["document_title"] = document.Title,
                        ["document_type"] = document.Type.ToString(),
                        ["source"] = document.FilePath,
                        ["chunk_method"] = "semantic_section"
                    }
                });
            }
        }

        _logger.LogInformation("Documento {Title} dividido em {ChunkCount} chunks",
            document.Title, chunks.Count);

        return chunks;
    }

    private List<string> SplitIntoSections(string content)
    {
        var sections = new List<string>();

        // Divisão por títulos (markdown style)
        var titlePattern = @"(?m)^#{1,3}\s+.+$";
        var matches = System.Text.RegularExpressions.Regex.Matches(content, titlePattern);

        if (matches.Count > 0)
        {
            int lastIndex = 0;
            foreach (System.Text.RegularExpressions.Match match in matches)
            {
                if (lastIndex < match.Index)
                {
                    var section = content.Substring(lastIndex, match.Index - lastIndex);
                    if (!string.IsNullOrWhiteSpace(section))
                        sections.Add(section);
                }
                lastIndex = match.Index;
            }

            // Adiciona a última seção
            if (lastIndex < content.Length)
            {
                var lastSection = content.Substring(lastIndex);
                if (!string.IsNullOrWhiteSpace(lastSection))
                    sections.Add(lastSection);
            }
        }
        else
        {
            // Se não há títulos, divide por parágrafos
            sections = content.Split(new[] { "\n\n", "\r\n\r\n" },
                StringSplitOptions.RemoveEmptyEntries).ToList();
        }

        return sections.Where(s => !string.IsNullOrWhiteSpace(s)).ToList();
    }

    private async Task<List<DocumentChunk>> SplitLargeSectionAsync(
        string section, string documentId, int baseIndex)
    {
        var chunks = new List<DocumentChunk>();
        const int maxChunkSize = 1000;
        const int overlap = 100;

        for (int i = 0; i < section.Length; i += maxChunkSize - overlap)
        {
            var chunkSize = Math.Min(maxChunkSize, section.Length - i);
            var chunk = section.Substring(i, chunkSize);

            // Tenta quebrar em uma sentença completa
            if (i + chunkSize < section.Length)
            {
                var lastPeriod = chunk.LastIndexOf('.');
                var lastNewLine = chunk.LastIndexOf('\n');
                var breakPoint = Math.Max(lastPeriod, lastNewLine);

                if (breakPoint > maxChunkSize / 2) // Se encontrou um bom ponto de quebra
                {
                    chunk = chunk.Substring(0, breakPoint + 1);
                    i = i + breakPoint + 1 - (maxChunkSize - overlap);
                }
            }

            chunks.Add(new DocumentChunk
            {
                DocumentId = documentId,
                Content = chunk.Trim(),
                ChunkIndex = baseIndex + chunks.Count,
                Metadata = new Dictionary<string, object>
                {
                    ["chunk_method"] = "recursive_split",
                    ["is_large_section"] = true
                }
            });
        }

        return chunks;
    }
}

// Serviço Principal de Ingestão
public class DocumentIngestionService : IDocumentIngestionService
{
    private readonly IDocumentLoader _documentLoader;
    private readonly ITextSplitter _textSplitter;
    private readonly ISemanticTextMemory _memory;
    private readonly ILogger<DocumentIngestionService> _logger;

    private const string MemoryCollectionName = "clinical-protocols";

    public DocumentIngestionService(
        IDocumentLoader documentLoader,
        ITextSplitter textSplitter,
        ISemanticTextMemory memory,
        ILogger<DocumentIngestionService> logger)
    {
        _documentLoader = documentLoader;
        _textSplitter = textSplitter;
        _memory = memory;
        _logger = logger;
    }

    public async Task IngestDocumentsAsync(string directory)
    {
        _logger.LogInformation("Iniciando ingestão de documentos de: {Directory}", directory);

        // 1. Carrega documentos
        var documents = await _documentLoader.LoadDocumentsAsync(directory);
        _logger.LogInformation("Carregados {Count} documentos", documents.Count);

        if (!documents.Any())
        {
            _logger.LogWarning("Nenhum documento encontrado para ingestão");
            return;
        }

        // 2. Processa cada documento
        var totalChunks = 0;
        var processedDocs = 0;

        foreach (var document in documents)
        {
            try
            {
                _logger.LogInformation("Processando: {Title}", document.Title);

                // Divide o documento em chunks
                var chunks = await _textSplitter.SplitDocumentAsync(document);

                // Indexa cada chunk na memória vetorial
                foreach (var chunk in chunks)
                {
                    var memoryRecord = new MemoryRecord(
                        metadata: new MemoryRecordMetadata(
                            isReference: false,
                            id: chunk.Id,
                            text: chunk.Content,
                            description: $"Chunk {chunk.ChunkIndex} do documento {document.Title}",
                            externalSourceName: document.FilePath,
                            additionalMetadata: JsonSerializer.Serialize(chunk.Metadata)
                        ),
                        embedding: null, // Será gerado automaticamente
                        key: chunk.Id,
                        timestamp: DateTimeOffset.UtcNow
                    );

                    await _memory.SaveInformationAsync(
                        collection: MemoryCollectionName,
                        text: chunk.Content,
                        id: chunk.Id,
                        description: $"Protocolo clínico - {document.Title}",
                        additionalMetadata: JsonSerializer.Serialize(new
                        {
                            document_id = document.Id,
                            document_title = document.Title,
                            document_type = document.Type.ToString(),
                            chunk_index = chunk.ChunkIndex,
                            source = document.FilePath
                        })
                    );
                }

                totalChunks += chunks.Count;
                processedDocs++;

                _logger.LogInformation("✅ Processado: {Title} ({ChunkCount} chunks)",
                    document.Title, chunks.Count);
            }
            catch (Exception ex)
            {
                _logger.LogError(ex, "❌ Erro ao processar documento: {Title}", document.Title);
            }
        }

        _logger.LogInformation("🎉 Ingestão concluída! Processados {ProcessedDocs}/{TotalDocs} documentos, {TotalChunks} chunks indexados",
            processedDocs, documents.Count, totalChunks);
    }
}

// appsettings.json (configuração)
/*
{
  "AzureOpenAI": {
    "Endpoint": "https://your-aoai-resource.openai.azure.com/",
    "ApiKey": "your-api-key",
    "ChatModelId": "gpt-4",
    "EmbeddingModelId": "text-embedding-ada-002"
  },
  "AzureAISearch": {
    "Endpoint": "https://your-search-service.search.windows.net",
    "ApiKey": "your-search-api-key"
  },
  "Logging": {
    "LogLevel": {
      "Default": "Information"
    }
  }
}
*/