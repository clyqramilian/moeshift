// Tests for the tool-call substring constraint (common/substring-constraint.*).
// Optional argument: a vocab GGUF (e.g. models/ggml-vocab-qwen35.gguf) to test
// token masking and a simulated decode against a real tokenizer.

#include "substring-constraint.h"

#include "common.h"
#include "llama.h"
#include "ggml.h"

#include <nlohmann/json.hpp>

#ifdef NDEBUG
#undef NDEBUG
#endif

#include <cassert>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

static const std::string FILE_PATH = "/work/proj/src/app.ts";

static const std::string FILE_TEXT =
    "import { readFile } from \"node:fs/promises\"\n"
    "\n"
    "export async function load(path: string) {\n"
    "  const text = await readFile(path, \"utf8\")\n"
    "  if (text.includes(\"\\\\\")) {\n"
    "    console.log(\"caf\xC3\xA9 \xF0\x9F\x98\x80\")\n"
    "  }\n"
    "\treturn text.split(\"\\n\")\n"
    "}\n"
    "\n"
    "export function add(a: number, b: number) {\n"
    "  return a + b\n"
    "}\n";

static std::shared_ptr<const common_substring_constraint_params> make_params() {
    auto p = std::make_shared<common_substring_constraint_params>();
    p->path_arg = "filePath";
    p->text_arg = "oldString";
    p->files[FILE_PATH] = FILE_TEXT;
    p->files["/work/proj/README.md"] = "# Project\n";
    return p;
}

static const std::string XML_PREFIX =
    "I will fix it.\n<tool_call>\n<function=edit>\n<parameter=filePath>\n" + FILE_PATH +
    "\n</parameter>\n<parameter=oldString>\n";

static const std::string JSON_PREFIX =
    "<|message_model|>edit<|content_invoke_tool_json|>{\"name\": \"edit\", \"args\": {\"filePath\": \"" + FILE_PATH +
    "\", \"oldString\": \"";

static void test_index() {
    std::mt19937 rng(42);
    for (int round = 0; round < 50; round++) {
        std::string text;
        const int n = 1 + rng() % 60;
        for (int i = 0; i < n; i++) {
            text += (char) ('a' + rng() % 3);
        }
        common_substring_index index(text);
        for (int q = 0; q < 200; q++) {
            std::string s;
            const int m = rng() % 8;
            for (int i = 0; i < m; i++) {
                s += (char) ('a' + rng() % 4);
            }
            assert(index.contains(s) == (text.find(s) != std::string::npos));
        }
        for (size_t i = 0; i < text.size(); i++) {
            for (size_t j = i; j <= text.size(); j++) {
                assert(index.contains(text.substr(i, j - i)));
            }
        }
    }
    common_substring_index index(FILE_TEXT);
    assert(index.contains("caf\xC3\xA9"));
    assert(!index.contains("caf\xC3\xA8"));
    printf("  index: ok\n");
}

static void test_xml() {
    common_substring_tracker t(make_params());
    t.accept("<tool_call>\n<function=edit>\n<parameter=filePath>\n");
    assert(!t.active());
    t.accept(XML_PREFIX);
    assert(t.active());

    assert(t.allows("export"));
    assert(t.allows("  return a + b\n}"));
    assert(!t.allows("    return a + b"));      // wrong indentation
    assert(!t.allows("export def"));
    assert(t.allows("\n</parameter>"));         // empty value
    assert(!t.allows(""));                      // empty pieces never pass while active

    t.accept("  return a");
    assert(t.allows(" + b\n</parameter>\n<parameter=newString>"));
    assert(t.allows(" </parameter>"));          // one trailing whitespace is dropped by the parser
    assert(t.allows("</parameter>"));
    assert(t.allows("  </parameter>"));         // value "  return a " (one trailing space dropped)
    assert(!t.allows("   </parameter>"));       // "  return a  " is not in the file
    assert(!t.allows("\n</parameterx"));
    assert(t.allows("\n</par"));                // token straddling the closing tag
    t.accept(" + b\n");
    assert(t.active());
    t.accept("</parameter>\n<parameter=newString>\n  return a - b\n</parameter>\n</function>\n</tool_call>");
    assert(!t.active());
    assert(t.n_completed() == 1);

    // leading newline is dropped, the next one is content
    common_substring_tracker t2(make_params());
    t2.accept(XML_PREFIX.substr(0, XML_PREFIX.size() - 1));
    assert(t2.allows("\nexport"));
    assert(t2.allows("\n\n\nexport"));           // value "\n\nexport"
    assert(!t2.allows("\n\n\n\nexport"));
    printf("  xml: ok\n");
}

static void test_json() {
    common_substring_tracker t(make_params());
    t.accept(JSON_PREFIX);
    assert(t.active());

    assert(t.allows("readFile(path, \\\"utf8\\\")\\n  if"));
    assert(t.allows("readFile(path, \"utf8"));                  // the quote closes the value "readFile(path, "
    assert(!t.allows("readFile(path , \""));
    assert(t.allows("text.includes(\\\"\\\\\\\\\\\")"));        // \"\\\\\" -> "\\"
    assert(!t.allows("text.includes(\\\"\\\\\\\")"));           // \"\\\" -> "\" (not in the file)
    assert(t.allows("caf\\u00e9"));
    assert(t.allows("caf\\u00E9 \\ud83d\\ude00"));
    assert(!t.allows("caf\\u00e8"));
    assert(!t.allows("\\ude00"));                               // lone low surrogate
    assert(!t.allows("\\ud83dx"));                              // high surrogate without its pair
    assert(t.allows("\\ud83d"));                               // completable by \\ude00
    assert(!t.allows("\\ud83e"));                              // no character of the file starts this way
    assert(!t.allows("\\udadb"));
    assert(t.allows("\\u00"));
    assert(!t.allows("\\u4"));                                 // no U+4xxx character in the file
    assert(t.allows("caf\\u00"));
    assert(!t.allows("caf\\u00e8"));
    assert(t.allows("text\\u"));                               // \\u0020 or \\u002e follow "text"
    assert(!t.allows("a + b\\n}\\n\\u"));                     // end of file: nothing follows
    assert(!t.allows("\\q"));
    assert(t.allows("\\treturn text"));
    assert(t.allows("\\u0009return text"));

    t.accept("export function add(a: number, b: number) {\\n  return a + b\\n}");
    assert(t.allows("\\n\", \"newString\": \"x\"}}"));
    t.accept("\", \"newString\": \"export function add() {}\"}}<|end_message|>");
    assert(!t.active());
    assert(t.n_completed() == 1);
    printf("  json: ok\n");
}

static void test_paths() {
    // relative path resolves to the one file ending with it
    common_substring_tracker rel(make_params());
    rel.accept("<tool_call>\n<function=edit>\n<parameter=filePath>\nsrc/app.ts\n</parameter>\n<parameter=oldString>\n");
    assert(rel.active());
    assert(!rel.allows("# Project"));

    common_substring_tracker readme(make_params());
    readme.accept("{\"name\": \"edit\", \"arguments\": {\"filePath\": \"./README.md\", \"oldString\": \"");
    assert(readme.active());
    assert(readme.allows("# Project"));
    assert(!readme.allows("export"));

    // unknown file: no constraint
    common_substring_tracker unknown(make_params());
    unknown.accept("{\"name\": \"edit\", \"arguments\": {\"filePath\": \"/elsewhere/app.ts\", \"oldString\": \"");
    assert(!unknown.active());

    // text argument before the path: no constraint, and no stale path afterwards
    common_substring_tracker order(make_params());
    order.accept("{\"name\": \"edit\", \"arguments\": {\"oldString\": \"zzz\", \"filePath\": \"" + FILE_PATH + "\"");
    assert(!order.active());

    // a new call forgets the previous path
    common_substring_tracker calls(make_params());
    calls.accept("<function=read>\n<parameter=filePath>\n" + FILE_PATH + "\n</parameter>\n</function>\n");
    calls.accept("<function=edit>\n<parameter=oldString>\n");
    assert(!calls.active());

    // marker split across pieces
    common_substring_tracker split(make_params());
    for (size_t i = 0; i < XML_PREFIX.size(); i++) {
        assert(split.active() == (i == XML_PREFIX.size() - 1)); // active right after "<parameter=oldString>"
        split.accept(XML_PREFIX.substr(i, 1));
    }
    assert(split.active());

    // several values for one path (multiedit-style JSON)
    common_substring_tracker multi(make_params());
    multi.accept("{\"name\": \"multiedit\", \"arguments\": {\"filePath\": \"" + FILE_PATH + "\", \"edits\": [{\"oldString\": \"");
    assert(multi.active());
    multi.accept("return a + b\", \"newString\": \"return b + a\"}, {\"oldString\": \"");
    assert(multi.active());
    assert(!multi.allows("nope"));

    // a token that completes the argument name may already carry value bytes
    common_substring_tracker la(make_params());
    la.accept(XML_PREFIX.substr(0, XML_PREFIX.size() - 2)); // "...<parameter=oldString"
    assert(!la.active() && la.needs_check());
    assert(la.allows(">"));
    assert(la.allows(">\n"));
    assert(la.allows(">\nexport"));
    assert(la.allows(">\n\n\n\n"));   // value "\n\n" plus one dropped trailing newline
    assert(!la.allows(">\n\n\n\n\n")); // "\n\n\n" is not in the file
    assert(!la.allows(">\nexport def"));
    la.accept(">\nexport");
    assert(la.active());

    common_substring_tracker lj(make_params());
    lj.accept(JSON_PREFIX.substr(0, JSON_PREFIX.size() - 2)); // "...\"oldString\":"
    assert(lj.needs_check());
    assert(lj.allows(" \"export"));
    assert(lj.allows(" \"\""));
    assert(!lj.allows(" \"---"));
    lj.accept(" ");
    assert(lj.needs_check());
    assert(!lj.allows("\"---"));

    common_substring_tracker lu(make_params()); // unknown file: nothing to check
    lu.accept("{\"name\": \"edit\", \"arguments\": {\"filePath\": \"/elsewhere\", \"oldString\"");
    assert(!lu.needs_check());

    // abandon leaves the value unconstrained
    common_substring_tracker ab(make_params());
    ab.accept(XML_PREFIX);
    ab.abandon();
    assert(!ab.active());
    assert(ab.allows("anything"));
    printf("  paths: ok\n");
}

// Decode with a "model" that prefers a wrong oldString (wrong indentation and a
// misremembered identifier). The constraint must keep the value a substring
// and let it close.
static void test_vocab(const char * vocab_path) {
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(vocab_path, mparams);
    assert(model);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    std::vector<std::string> pieces(n_vocab);
    for (llama_token t = 0; t < n_vocab; t++) {
        pieces[t] = common_token_to_piece(vocab, t, true);
    }

    // a larger file for timing: the test file repeated with numbered functions (~2500 lines)
    std::string big = FILE_TEXT;
    for (int i = 0; i < 200; i++) {
        big += "\nexport function f" + std::to_string(i) + "(x: number) {\n  const y = x * " + std::to_string(i) +
               "\n  if (y > 10) {\n    return \"large\"\n  }\n  // keep \"" + std::to_string(i) + "\" stable\n"
               "  return y.toString()\n}\n";
    }
    auto params = std::make_shared<common_substring_constraint_params>();
    params->path_arg = "filePath";
    params->text_arg = "oldString";
    params->files[FILE_PATH] = big;

    // end of the generated value: </parameter>, or the first unescaped quote
    auto value_end = [](const std::string & out, bool json) {
        if (!json) {
            return out.find("</parameter>");
        }
        for (size_t i = 0; i < out.size(); i++) {
            if (out[i] == '\\') {
                i++;
            } else if (out[i] == '"') {
                return i;
            }
        }
        return std::string::npos;
    };

    struct scenario { std::string prefix; std::string wanted; std::string close; bool json; };
    const scenario scenarios[] = {
        { XML_PREFIX,  "  const text = await readFil(path, \"utf8\")\n",    "\n</parameter>", false },
        { JSON_PREFIX, "  const text = await readFil(path, \\\"utf8\\\")", "\"",              true  },
    };

    std::mt19937 rng(7);
    for (const auto & sc : scenarios) {
        llama_sampler * smpl = common_substring_constraint_init(vocab, params);
        for (llama_token tok : common_tokenize(vocab, sc.prefix, false, true)) {
            llama_sampler_accept(smpl, tok);
        }

        std::vector<llama_token_data> cur(n_vocab);
        std::string out;
        std::string target = sc.wanted + sc.close; // what the "model" wants to write
        int64_t t_first = 0;
        int64_t t_rest  = 0;
        int steps = 0;
        while (value_end(out, sc.json) == std::string::npos) {
            assert(steps < 200);
            if (target.compare(0, out.size(), out) != 0) {
                target = out + sc.close; // drifted from the wanted text: try to close the value
            }
            const std::string rest = target.substr(out.size());
            for (llama_token t = 0; t < n_vocab; t++) {
                const std::string & p = pieces[t];
                float logit = std::uniform_real_distribution<float>(0.0f, 1.0f)(rng);
                if (!p.empty() && rest.compare(0, p.size(), p) == 0) {
                    logit += 10.0f + p.size(); // longest matching token first
                }
                cur[t] = { t, logit, 0.0f };
            }
            llama_token_data_array cur_p = { cur.data(), cur.size(), -1, false };

            const int64_t t0 = ggml_time_us();
            llama_sampler_apply(smpl, &cur_p);
            (steps == 0 ? t_first : t_rest) += ggml_time_us() - t0;

            size_t best = SIZE_MAX;
            for (size_t i = 0; i < cur_p.size; i++) {
                if (cur_p.data[i].logit != -INFINITY && (best == SIZE_MAX || cur_p.data[i].logit > cur_p.data[best].logit)) {
                    best = i;
                }
            }
            assert(best != SIZE_MAX);
            const llama_token tok = cur_p.data[best].id;
            assert(common_substring_constraint_allows(smpl, tok));
            llama_sampler_accept(smpl, tok);
            out += pieces[tok];
            steps++;
        }

        std::string value = out.substr(0, value_end(out, sc.json));
        if (sc.json) {
            value = nlohmann::json::parse("\"" + value + "\"").get<std::string>();
        } else if (!value.empty() && std::isspace((unsigned char) value.back())) {
            value.pop_back(); // the parser drops one trailing whitespace character
        }
        assert(big.find(value) != std::string::npos);
        printf("  vocab %s: value \"%s\" in %d steps; first step %.1f ms (builds token pieces), then %.2f ms/step\n",
               sc.json ? "json" : "xml", value.c_str(), steps, t_first / 1000.0,
               steps > 1 ? t_rest / 1000.0 / (steps - 1) : 0.0);
        llama_sampler_free(smpl);
    }

    // index build time for the larger file
    const int64_t t0 = ggml_time_us();
    common_substring_index index(big);
    printf("  index of %zu bytes built in %.2f ms\n", big.size(), (ggml_time_us() - t0) / 1000.0);

    llama_model_free(model);
}

int main(int argc, char ** argv) {
    printf("test-substring-constraint\n");
    test_index();
    test_xml();
    test_json();
    test_paths();
    if (argc > 1) {
        llama_backend_init();
        test_vocab(argv[1]);
        llama_backend_free();
    }
    printf("all tests passed\n");
    return 0;
}
