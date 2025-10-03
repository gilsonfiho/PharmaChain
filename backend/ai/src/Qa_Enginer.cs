// PharmaChainQA.cs - Sistema Completo de QA com Ollama
using OllamaSharp;
using System.Text;
using System.Text.Json;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Configuration;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Hosting;

namespace PharmaChain.QA;

// ===============================
// PROGRAM PRINCIPAL
// ===============================
public class Program
{
    public static async Task Main(string[] args)
    {
        var host = CreateHost();
        var qaHandler = host.Services.GetRequiredService<QAHandler>();

        Console.WriteLine("=== PharmaChain QA System com Ollama ===");
        Console.WriteLine("Sistema de perguntas sobre protocolos farmacêuticos");
        Console.WriteLine("Digite 'sair' para encerrar, 'limpar' para limpar histórico");
        Console.WriteLine("Certifique-se de que o Ollama está rodando com o modelo configurado");
        Console.WriteLine();

        // Testa conexão com vector store
        await TestVectorStore(host.Services.GetRequiredService<IVectorStore>());

        // Loop principal de interação
        while (true)
        {
            Console.Write("💊 Pergunta: ");
            var input = Console.ReadLine()?.Trim();

            if (string.IsNullOrEmpty(input))
                continue;

            if (input.ToLower() == "sair")
                break;

            if (input.ToLower() == "limpar")
            {
                qaHandler.ClearHistory();
                Console.WriteLine("✅ Histórico limpo!");
                continue;
            }

            Console.WriteLine("\n🤔 Analisando protocolos e gerando resposta...");

            try
            {
                // Detecta contexto do paciente da pergunta (exemplo básico)
                var patientContext = ExtractPatientContext(input);

                var response = await qaHandler.AskAsync(input, patientContext);

                Console.WriteLine($"\n📋 Resposta baseada nos protocolos:");
                Console.WriteLine($"{response}");
                Console.WriteLine(new string('=', 60));
            }
            catch (Exception ex)
            {
                Console.WriteLine($"\n❌ Erro: {ex.Message}");
                Console.WriteLine("Verifique se o Ollama está rodando e o modelo está disponível.");
            }
        }

        Console.WriteLine("\nObrigado por usar o PharmaChain! 🚀");
    }

    private static IHost CreateHost()
    {
        return Host.CreateDefaultBuilder()
            .ConfigureServices((context, services) =>
            {
                var configuration = context.Configuration;

                // Configurações do Ollama
                var ollamaUrl = configuration["Ollama:BaseUrl"] ?? "http://localhost:11434";
                var chatModel = configuration["Ollama:ChatModel"] ?? "llama3.2";
                var embeddingModel = configuration["Ollama:EmbeddingModel"] ?? "nomic-embed-text";

                services.AddSingleton(new OllamaApiClient(new Uri(ollamaUrl)));
                services.AddSingleton<OllamaConfig>(new OllamaConfig
                {
                    ChatModel = chatModel,
                    EmbeddingModel = embeddingModel
                });

                // Registrar serviços
                services.AddScoped<IEmbeddingService, OllamaEmbeddingService>();
                services.AddScoped<IVectorStore, SimpleVectorStore>();
                services.AddScoped<IPharmacyQAEngine, PharmacyQAEngine>();
                services.AddScoped<QAHandler>();
            })
            .Build();
    }

    private static async Task TestVectorStore(IVectorStore vectorStore)
    {
        try
        {
            var testResults = await vectorStore.SearchAsync("diabetes", topK: 1);
            if (!testResults.Any())
            {
                Console.WriteLine("⚠️  ATENÇÃO: Nenhum protocolo encontrado no vector store.");
                Console.WriteLine("   Execute primeiro o processo de ingestão para indexar os protocolos.");
                Console.WriteLine("   Comando: dotnet run --project PharmaChain.Ingestion");
            }
            else
            {
                Console.WriteLine($"✅ Vector store carregado com sucesso! ({testResults.Count} protocolos encontrados)");
            }
        }
        catch (Exception ex)
        {
            Console.WriteLine($"❌ Erro ao acessar vector store: {ex.Message}");
        }

        Console.WriteLine();
    }

    private static PatientContext? ExtractPatientContext(string question)
    {
        var lowerQuestion = question.ToLower();

        // Detecta condições comuns na pergunta
        var conditions = new List<string>();
        var medications = new List<string>();

        if (lowerQuestion.Contains("diabetes") || lowerQuestion.Contains("diabético"))
            conditions.Add("Diabetes");
        if (lowerQuestion.Contains("hipertensão") || lowerQuestion.Contains("hipertenso"))
            conditions.Add("Hipertensão");
        if (lowerQuestion.Contains("metformina"))
            medications.Add("Metformina");
        if (lowerQuestion.Contains("insulina"))
            medications.Add("Insulina");

        if (conditions.Any() || medications.Any())
        {
            return new PatientContext
            {
                PatientId = "contexto-detectado",
                Conditions = conditions,
                CurrentMedications = medications
            };
        }

        return null;
    }
}

// ===============================
// MODELOS DE CONFIGURAÇÃO
// ===============================
public class OllamaConfig
{
    public string ChatModel { get; set; } = "llama3.2";
    public string EmbeddingModel { get; set; } = "nomic-embed-text";
}

// ===============================
// INTERFACES
// ===============================
public interface IPharmacyQAEngine
{
    Task<QAResponse> AskAsync(string question, PatientContext? patientContext = null);
    Task<QAResponse> AskWithHistoryAsync(string question, List<ConversationTurn> history, PatientContext? patientContext = null);
}

public interface IEmbeddingService
{
    Task<float[]> GenerateEmbeddingAsync(string text);
}

public interface IVectorStore
{
    Task<List<VectorSearchResult>> SearchAsync(string query, int topK = 5, double minScore = 0.7);
}

// ===============================
// MODELOS DE DADOS
// ===============================
public class QAResponse
{
    public string Answer { get; set; } = string.Empty;
    public List<RetrievedDocument> SourceDocuments { get; set; } = new();
    public double ConfidenceScore { get; set; }
    public string ResponseId { get; set; } = Guid.NewGuid().ToString();
    public DateTime Timestamp { get; set; } = DateTime.UtcNow;
    public Dictionary<string, object> Metadata { get; set; } = new();
}

public class RetrievedDocument
{
    public string Id { get; set; } = string.Empty;
    public string Content { get; set; } = string.Empty;
    public string Source { get; set; } = string.Empty;
    public double RelevanceScore { get; set; }
    public Dictionary<string, object> Metadata { get; set; } = new();
}

public class ConversationTurn
{
    public string Question { get; set; } = string.Empty;
    public string Answer { get; set; } = string.Empty;
    public DateTime Timestamp { get; set; }
}

public class PatientContext
{
    public string PatientId { get; set; } = string.Empty;
    public int Age { get; set; }
    public string Gender { get; set; } = string.Empty;
    public List<string> Conditions { get; set; } = new();
    public List<string> CurrentMedications { get; set; } = new();
    public List<string> Allergies { get; set; } = new();
    public Dictionary<string, object> AdditionalInfo { get; set; } = new();
}

public class DocumentChunk
{
    public string Id { get; set; } = Guid.NewGuid().ToString();
    public string DocumentId { get; set; } = string.Empty;
    public string Content { get; set; } = string.Empty;
    public int ChunkIndex { get; set; }
    public float[] Embedding { get; set; } = Array.Empty<float>();
    public Dictionary<string, object> Metadata { get; set; } = new();
}

public class VectorSearchResult
{
    public DocumentChunk Chunk { get; set; } = new();
    public double Score { get; set; }
}

// ===============================
// SERVIÇO DE EMBEDDINGS OLLAMA
// ===============================
public class OllamaEmbeddingService : IEmbeddingService
{
    private readonly OllamaApiClient _ollama;
    private readonly OllamaConfig _config;
    private readonly ILogger<OllamaEmbeddingService> _logger;

    public OllamaEmbeddingService(
        OllamaApiClient ollama,
        OllamaConfig config,
        ILogger<OllamaEmbeddingService> logger)
    {
        _ollama = ollama;
        _config = config;
        _logger = logger;
    }

    public async Task<float[]> GenerateEmbeddingAsync(string text)
    {
        try
        {
            var request = new EmbedRequest
            {
                Model = _config.EmbeddingModel,
                Input = text
            };

            var response = await _ollama.Embed(request);
            var embedding = response.Embeddings.FirstOrDefault()?.ToArray() ?? Array.Empty<float>();

            _logger.LogDebug("Embedding gerado para texto de {Length} caracteres", text.Length);
            return embedding;
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro ao gerar embedding");
            throw;
        }
    }
}

// ===============================
// VECTOR STORE SIMPLES
// ===============================
public class SimpleVectorStore : IVectorStore
{
    private readonly string _vectorDbPath;
    private readonly ILogger<SimpleVectorStore> _logger;
    private readonly IEmbeddingService _embeddingService;

    public SimpleVectorStore(
        IEmbeddingService embeddingService,
        ILogger<SimpleVectorStore> logger,
        IConfiguration configuration)
    {
        _embeddingService = embeddingService;
        _logger = logger;

        var basePath = configuration["PharmaChain:VectorStorePath"] ?? @"C:\PharmaChain\vectorstore";
        _vectorDbPath = Path.Combine(basePath, "chunks.json");

        Directory.CreateDirectory(Path.GetDirectoryName(_vectorDbPath)!);
    }

    public async Task<List<VectorSearchResult>> SearchAsync(string query, int topK = 5, double minScore = 0.7)
    {
        try
        {
            if (!File.Exists(_vectorDbPath))
            {
                _logger.LogWarning("Arquivo do vector store não encontrado: {Path}", _vectorDbPath);
                return new List<VectorSearchResult>();
            }

            // Carrega chunks
            var json = await File.ReadAllTextAsync(_vectorDbPath);
            var chunks = JsonSerializer.Deserialize<List<DocumentChunk>>(json) ?? new();

            if (!chunks.Any())
            {
                _logger.LogWarning("Nenhum chunk encontrado no vector store");
                return new List<VectorSearchResult>();
            }

            // Gera embedding da query
            var queryEmbedding = await _embeddingService.GenerateEmbeddingAsync(query);

            // Calcula similaridade
            var results = new List<VectorSearchResult>();

            foreach (var chunk in chunks)
            {
                if (chunk.Embedding.Length == 0) continue;

                var similarity = CosineSimilarity(queryEmbedding, chunk.Embedding);

                if (similarity >= minScore)
                {
                    results.Add(new VectorSearchResult
                    {
                        Chunk = chunk,
                        Score = similarity
                    });
                }
            }

            var topResults = results.OrderByDescending(r => r.Score).Take(topK).ToList();
            _logger.LogInformation("Busca retornou {Count} resultados para query: {Query}", topResults.Count, query);

            return topResults;
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro na busca do vector store");
            throw;
        }
    }

    private double CosineSimilarity(float[] vectorA, float[] vectorB)
    {
        if (vectorA.Length != vectorB.Length)
            return 0.0;

        double dotProduct = 0.0;
        double normA = 0.0;
        double normB = 0.0;

        for (int i = 0; i < vectorA.Length; i++)
        {
            dotProduct += vectorA[i] * vectorB[i];
            normA += vectorA[i] * vectorA[i];
            normB += vectorB[i] * vectorB[i];
        }

        if (normA == 0.0 || normB == 0.0)
            return 0.0;

        return dotProduct / (Math.Sqrt(normA) * Math.Sqrt(normB));
    }
}

// ===============================
// MOTOR DE QA PRINCIPAL
// ===============================
public class PharmacyQAEngine : IPharmacyQAEngine
{
    private readonly OllamaApiClient _ollama;
    private readonly OllamaConfig _config;
    private readonly IVectorStore _vectorStore;
    private readonly ILogger<PharmacyQAEngine> _logger;

    public PharmacyQAEngine(
        OllamaApiClient ollama,
        OllamaConfig config,
        IVectorStore vectorStore,
        ILogger<PharmacyQAEngine> logger)
    {
        _ollama = ollama;
        _config = config;
        _vectorStore = vectorStore;
        _logger = logger;
    }

    public async Task<QAResponse> AskAsync(string question, PatientContext? patientContext = null)
    {
        return await AskWithHistoryAsync(question, new List<ConversationTurn>(), patientContext);
    }

    public async Task<QAResponse> AskWithHistoryAsync(
        string question,
        List<ConversationTurn> history,
        PatientContext? patientContext = null)
    {
        try
        {
            _logger.LogInformation("Processando pergunta: {Question}", question);

            // 1. Buscar protocolos relevantes
            var searchResults = await _vectorStore.SearchAsync(question, topK: 5, minScore: 0.6);

            if (!searchResults.Any())
            {
                _logger.LogWarning("Nenhum protocolo relevante encontrado para: {Question}", question);
            }

            // 2. Construir contexto
            var context = BuildContext(searchResults, patientContext, history);

            // 3. Gerar resposta
            var prompt = BuildPharmacyPrompt(question, context, patientContext);
            var response = await GenerateResponseAsync(prompt);

            // 4. Construir resposta final
            var qaResponse = new QAResponse
            {
                Answer = response,
                SourceDocuments = searchResults.Select(r => new RetrievedDocument
                {
                    Id = r.Chunk.Id,
                    Content = r.Chunk.Content,
                    Source = r.Chunk.Metadata.GetValueOrDefault("document_title", "Protocolo").ToString() ?? "",
                    RelevanceScore = r.Score,
                    Metadata = r.Chunk.Metadata
                }).ToList(),
                ConfidenceScore = CalculateConfidenceScore(searchResults),
                Metadata = new Dictionary<string, object>
                {
                    ["model_used"] = _config.ChatModel,
                    ["protocols_found"] = searchResults.Count,
                    ["has_patient_context"] = patientContext != null,
                    ["avg_relevance_score"] = searchResults.Any() ? searchResults.Average(r => r.Score) : 0.0
                }
            };

            _logger.LogInformation("Resposta gerada com {SourceCount} protocolos (confiança: {Confidence:F2})",
                qaResponse.SourceDocuments.Count, qaResponse.ConfidenceScore);

            return qaResponse;
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro ao processar pergunta: {Question}", question);
            throw;
        }
    }

    private string BuildContext(
        List<VectorSearchResult> searchResults,
        PatientContext? patientContext,
        List<ConversationTurn> history)
    {
        var contextBuilder = new StringBuilder();

        // Contexto do histórico (últimas 3 interações)
        if (history.Any())
        {
            contextBuilder.AppendLine("HISTÓRICO DA CONVERSA:");
            foreach (var turn in history.TakeLast(3))
            {
                contextBuilder.AppendLine($"P: {turn.Question}");
                contextBuilder.AppendLine($"R: {turn.Answer}");
                contextBuilder.AppendLine();
            }
        }

        // Contexto do paciente
        if (patientContext != null)
        {
            contextBuilder.AppendLine("CONTEXTO DO PACIENTE:");
            if (patientContext.Age > 0)
                contextBuilder.AppendLine($"Idade: {patientContext.Age} anos");
            if (!string.IsNullOrEmpty(patientContext.Gender))
                contextBuilder.AppendLine($"Gênero: {patientContext.Gender}");
            if (patientContext.Conditions.Any())
                contextBuilder.AppendLine($"Condições médicas: {string.Join(", ", patientContext.Conditions)}");
            if (patientContext.CurrentMedications.Any())
                contextBuilder.AppendLine($"Medicamentos em uso: {string.Join(", ", patientContext.CurrentMedications)}");
            if (patientContext.Allergies.Any())
                contextBuilder.AppendLine($"Alergias conhecidas: {string.Join(", ", patientContext.Allergies)}");
            contextBuilder.AppendLine();
        }

        // Protocolos encontrados
        if (searchResults.Any())
        {
            contextBuilder.AppendLine("PROTOCOLOS CLÍNICOS RELEVANTES:");
            for (int i = 0; i < searchResults.Count; i++)
            {
                var result = searchResults[i];
                contextBuilder.AppendLine($"\n[PROTOCOLO {i + 1}] (Relevância: {result.Score:F2})");
                contextBuilder.AppendLine($"Documento: {result.Chunk.Metadata.GetValueOrDefault("document_title", "N/A")}");
                contextBuilder.AppendLine($"Conteúdo: {result.Chunk.Content}");
                contextBuilder.AppendLine(new string('-', 40));
            }
        }
        else
        {
            contextBuilder.AppendLine("ATENÇÃO: Nenhum protocolo específico foi encontrado para esta pergunta.");
            contextBuilder.AppendLine("Responda com base em conhecimento geral farmacêutico, mas indique a limitação.");
        }

        return contextBuilder.ToString();
    }

    private string BuildPharmacyPrompt(string question, string context, PatientContext? patientContext)
    {
        var prompt = $"""
            Você é um assistente farmacêutico especializado em protocolos clínicos brasileiros. 
            
            DIRETRIZES IMPORTANTES:
            - Responda SEMPRE em português brasileiro, de forma clara e profissional
            - Base suas respostas EXCLUSIVAMENTE nos protocolos clínicos fornecidos no contexto
            - Se não houver protocolos específicos, seja transparente sobre essa limitação
            - NUNCA faça prescrições médicas - sempre oriente a consultar um médico para diagnósticos e prescrições
            - Para medicamentos, sempre mencione a importância do acompanhamento médico
            - Seja preciso com dosagens, contraindicações e efeitos adversos
            - Se houver contexto do paciente, personalize as orientações de forma segura
            - Em caso de dúvidas sobre segurança, sempre priorize orientar a procurar ajuda médica imediatamente

            FORMATO DA RESPOSTA:
            - Comece com uma resposta direta à pergunta
            - Inclua informações relevantes dos protocolos
            - Termine com orientações sobre acompanhamento profissional quando apropriado
            - Use linguagem acessível mas tecnicamente correta

            CONTEXTO DISPONÍVEL:
            {context}

            PERGUNTA DO USUÁRIO:
            {question}

            RESPOSTA (baseada nos protocolos clínicos fornecidos):
            """;

        return prompt;
    }

    private async Task<string> GenerateResponseAsync(string prompt)
    {
        try
        {
            var request = new ChatRequest
            {
                Model = _config.ChatModel,
                Messages = new List<Message>
                {
                    new Message(ChatRole.User, prompt)
                },
                Options = new RequestOptions
                {
                    Temperature = 0.2f, // Baixa para consistência
                    TopP = 0.9f,
                    TopK = 40,
                    NumCtx = 4096 // Contexto maior para protocolos longos
                }
            };

            var response = await _ollama.Chat(request);
            var answer = response?.Message?.Content?.Trim() ?? "Não foi possível gerar uma resposta adequada.";

            _logger.LogDebug("Resposta gerada com {Length} caracteres", answer.Length);
            return answer;
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro ao gerar resposta com Ollama");
            throw new Exception("Erro na comunicação com o modelo de IA. Verifique se o Ollama está funcionando.", ex);
        }
    }

    private double CalculateConfidenceScore(List<VectorSearchResult> searchResults)
    {
        if (!searchResults.Any()) return 0.0;

        // Score baseado na qualidade e quantidade dos protocolos encontrados
        var avgScore = searchResults.Average(r => r.Score);
        var docCountFactor = Math.Min(searchResults.Count / 5.0, 1.0);
        var topScoreFactor = searchResults.Max(r => r.Score);

        return (avgScore * 0.4 + docCountFactor * 0.3 + topScoreFactor * 0.3);
    }
}

// ===============================
// HANDLER DE CONVERSAÇÃO
// ===============================
public class QAHandler
{
    private readonly IPharmacyQAEngine _qaEngine;
    private readonly ILogger<QAHandler> _logger;
    private readonly List<ConversationTurn> _history;
    private readonly string _logsDirectory;

    public QAHandler(
        IPharmacyQAEngine qaEngine,
        ILogger<QAHandler> logger,
        IConfiguration configuration)
    {
        _qaEngine = qaEngine;
        _logger = logger;
        _history = new List<ConversationTurn>();
        _logsDirectory = configuration["PharmaChain:LogsDirectory"] ?? @"C:\PharmaChain\logs";

        Directory.CreateDirectory(_logsDirectory);
    }

    public async Task<string> AskAsync(string question, PatientContext? patientContext = null)
    {
        try
        {
            var startTime = DateTime.UtcNow;

            var response = await _qaEngine.AskWithHistoryAsync(question, _history, patientContext);

            var processingTime = (DateTime.UtcNow - startTime).TotalSeconds;

            // Adiciona ao histórico
            _history.Add(new ConversationTurn
            {
                Question = question,
                Answer = response.Answer,
                Timestamp = DateTime.UtcNow
            });

            // Limita histórico a 10 interações para performance
            if (_history.Count > 10)
            {
                _history.RemoveAt(0);
            }

            // Log da interação
            _logger.LogInformation("Pergunta processada em {ProcessingTime:F2}s com {ProtocolCount} protocolos (confiança: {Confidence:F2})",
                processingTime, response.SourceDocuments.Count, response.ConfidenceScore);

            // Salva logs detalhados
            await SaveInteractionLogAsync(question, response, processingTime, patientContext);

            // Adiciona informações de contexto à resposta se baixa confiança
            var finalAnswer = response.Answer;
            if (response.ConfidenceScore < 0.5)
            {
                finalAnswer += "\n\n⚠️ Nota: Esta resposta foi gerada com base limitada nos protocolos disponíveis. " +
                             "Para informações mais específicas, consulte um farmacêutico ou médico.";
            }

            if (response.SourceDocuments.Any())
            {
                var sourceCount = response.SourceDocuments.Count;
                finalAnswer += $"\n\n📋 Resposta baseada em {sourceCount} protocolo(s) clínico(s).";
            }

            return finalAnswer;
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro ao processar pergunta: {Question}", question);
            return "Desculpe, ocorreu um erro ao processar sua pergunta. " +
                   "Verifique se o sistema está funcionando corretamente ou tente reformular a pergunta.";
        }
    }

    public void ClearHistory()
    {
        _history.Clear();
        _logger.LogInformation("Histórico de conversa limpo");
    }

    public List<ConversationTurn> GetHistory()
    {
        return _history.ToList();
    }

    public async Task<ConversationStats> GetStatsAsync()
    {
        return new ConversationStats
        {
            TotalQuestions = _history.Count,
            LastInteraction = _history.LastOrDefault()?.Timestamp,
            AverageResponseLength = _history.Any() ? _history.Average(h => h.Answer.Length) : 0
        };
    }

    private async Task SaveInteractionLogAsync(
        string question,
        QAResponse response,
        double processingTimeSeconds,
        PatientContext? patientContext)
    {
        try
        {
            var logEntry = new
            {
                Timestamp = DateTime.UtcNow,
                Question = question,
                Answer = response.Answer,
                ProcessingTimeSeconds = processingTimeSeconds,
                ConfidenceScore = response.ConfidenceScore,
                SourceDocuments = response.SourceDocuments.Select(d => new
                {
                    d.Source,
                    d.RelevanceScore,
                    ContentPreview = d.Content.Length > 200 ? d.Content[..200] + "..." : d.Content
                }).ToList(),
                PatientContext = patientContext != null ? new
                {
                    HasContext = true,
                    Age = patientContext.Age,
                    ConditionsCount = patientContext.Conditions.Count,
                    MedicationsCount = patientContext.CurrentMedications.Count
                } : new { HasContext = false },
                Metadata = response.Metadata
            };

            var options = new JsonSerializerOptions { WriteIndented = true };
            var json = JsonSerializer.Serialize(logEntry, options);

            var logFile = Path.Combine(_logsDirectory, $"qa_interactions_{DateTime.UtcNow:yyyyMMdd}.jsonl");
            await File.AppendAllTextAsync(logFile, json + Environment.NewLine);
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro ao salvar log de interação");
        }
    }
}

// ===============================
// MODELOS AUXILIARES
// ===============================
public class ConversationStats
{
    public int TotalQuestions { get; set; }
    public DateTime? LastInteraction { get; set; }
    public double AverageResponseLength { get; set; }
}

// ===============================
// API CONTROLLERS (OPCIONAL)
// ===============================
[Microsoft.AspNetCore.Mvc.ApiController]
[Microsoft.AspNetCore.Mvc.Route("api/[controller]")]
public class PharmacyQAController : Microsoft.AspNetCore.Mvc.ControllerBase
{
    private readonly IPharmacyQAEngine _qaEngine;
    private readonly ILogger<PharmacyQAController> _logger;
    private readonly QAHandler _qaHandler;

    public PharmacyQAController(
        IPharmacyQAEngine qaEngine,
        QAHandler qaHandler,
        ILogger<PharmacyQAController> logger)
    {
        _qaEngine = qaEngine;
        _qaHandler = qaHandler;
        _logger = logger;
    }

    [Microsoft.AspNetCore.Mvc.HttpPost("ask")]
    public async Task<Microsoft.AspNetCore.Mvc.IActionResult> Ask([Microsoft.AspNetCore.Mvc.FromBody] QAApiRequest request)
    {
        try
        {
            if (string.IsNullOrWhiteSpace(request.Question))
                return BadRequest(new { error = "Pergunta é obrigatória" });

            if (request.Question.Length > 1000)
                return BadRequest(new { error = "Pergunta muito longa (máximo 1000 caracteres)" });

            var response = await _qaEngine.AskAsync(request.Question, request.PatientContext);

            return Ok(new
            {
                success = true,
                data = response,
                timestamp = DateTime.UtcNow
            });
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro na API de QA");
            return StatusCode(500, new { error = "Erro interno do servidor" });
        }
    }

    [Microsoft.AspNetCore.Mvc.HttpPost("chat")]
    public async Task<Microsoft.AspNetCore.Mvc.IActionResult> Chat([Microsoft.AspNetCore.Mvc.FromBody] ChatApiRequest request)
    {
        try
        {
            var response = await _qaEngine.AskWithHistoryAsync(
                request.Question,
                request.History,
                request.PatientContext);

            return Ok(new
            {
                success = true,
                data = response,
                timestamp = DateTime.UtcNow
            });
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Erro na API de Chat");
            return StatusCode(500, new { error = "Erro interno do servidor" });
        }
    }

    [Microsoft.AspNetCore.Mvc.HttpGet("health")]
    public async Task<Microsoft.AspNetCore.Mvc.IActionResult> HealthCheck()
    {
        try
        {
            // Testa busca rápida no vector store
            var vectorStore = HttpContext.RequestServices.GetRequiredService<IVectorStore>();
            var testResults = await vectorStore.SearchAsync("teste", topK: 1);

            return Ok(new
            {
                status = "healthy",
                timestamp = DateTime.UtcNow,
                vectorstore_available = true,
                indexed_documents = testResults.Any()
            });
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "Health check falhou");
            return StatusCode(503, new
            {
                status = "unhealthy",
                timestamp = DateTime.UtcNow,
                error = ex.Message
            });
        }
    }
}

// DTOs para API
public class QAApiRequest
{
    public string Question { get; set; } = string.Empty;
    public PatientContext? PatientContext { get; set; }
}

public class ChatApiRequest
{
    public string Question { get; set; } = string.Empty;
    public List<ConversationTurn> History { get; set; } = new();
    public PatientContext? PatientContext { get; set; }
}

// ===============================
// EXTENSÕES PARA DEPENDENCY INJECTION
// ===============================
public static class ServiceCollectionExtensions
{
    public static IServiceCollection AddPharmaChainQA(
        this IServiceCollection services,
        IConfiguration configuration)
    {
        // Configurações do Ollama
        var ollamaUrl = configuration["Ollama:BaseUrl"] ?? "http://localhost:11434";
        var chatModel = configuration["Ollama:ChatModel"] ?? "llama3.2";
        var embeddingModel = configuration["Ollama:EmbeddingModel"] ?? "nomic-embed-text";

        // Registrar clientes e configurações
        services.AddSingleton(new OllamaApiClient(new Uri(ollamaUrl)));
        services.AddSingleton(new OllamaConfig
        {
            ChatModel = chatModel,
            EmbeddingModel = embeddingModel
        });

        // Registrar serviços
        services.AddScoped<IEmbeddingService, OllamaEmbeddingService>();
        services.AddScoped<IVectorStore, SimpleVectorStore>();
        services.AddScoped<IPharmacyQAEngine, PharmacyQAEngine>();
        services.AddScoped<QAHandler>();

        return services;
    }

    public static IServiceCollection AddPharmaChainQAApi(
        this IServiceCollection services,
        IConfiguration configuration)
    {
        services.AddPharmaChainQA(configuration);
        services.AddControllers();

        return services;
    }
}

// ===============================
// CONFIGURAÇÃO PARA WEB API
// ===============================
public class ApiStartup
{
    public IConfiguration Configuration { get; }

    public ApiStartup(IConfiguration configuration)
    {
        Configuration = configuration;
    }

    public void ConfigureServices(IServiceCollection services)
    {
        services.AddPharmaChainQAApi(Configuration);

        // CORS para desenvolvimento
        services.AddCors(options =>
        {
            options.AddPolicy("Development", builder =>
            {
                builder.AllowAnyOrigin()
                       .AllowAnyMethod()
                       .AllowAnyHeader();
            });
        });

        // Swagger para documentação da API
        services.AddEndpointsApiExplorer();
        services.AddSwaggerGen(c =>
        {
            c.SwaggerDoc("v1", new Microsoft.OpenApi.Models.OpenApiInfo
            {
                Title = "PharmaChain QA API",
                Version = "v1",
                Description = "API para sistema de perguntas sobre protocolos farmacêuticos"
            });
        });
    }

    public void Configure(Microsoft.AspNetCore.Builder.IApplicationBuilder app, Microsoft.AspNetCore.Hosting.IWebHostEnvironment env)
    {
        if (env.IsDevelopment())
        {
            app.UseDeveloperExceptionPage();
            app.UseSwagger();
            app.UseSwaggerUI();
            app.UseCors("Development");
        }

        app.UseRouting();
        app.UseEndpoints(endpoints =>
        {
            endpoints.MapControllers();
        });
    }
}
