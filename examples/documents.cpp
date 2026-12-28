// SPDX-License-Identifier: MIT
//
// Finds the notes closest to a question, the way the retrieval step of a RAG
// pipeline does. Usage: documents "your question"
//
// embed() here only compares spelling: it counts groups of three letters in words of
// four letters or more. A real application would call an embedding model, which
// compares meaning.
#include <vecindex/index.hpp>

#include <array>
#include <cctype>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

constexpr std::size_t dimensions = 256;

std::vector<float> embed(const std::string& text) {
    std::vector<float> v(dimensions);
    std::string word = " ";
    const auto add_word = [&] {
        word += ' ';
        for (std::size_t i = 0; word.size() >= 6 && i + 3 <= word.size(); ++i) {
            std::uint32_t hash = 2166136261u;
            for (std::size_t j = i; j < i + 3; ++j) {
                hash = (hash ^ static_cast<unsigned char>(word[j])) * 16777619u;
            }
            v[(hash ^ (hash >> 15)) % dimensions] += 1;
        }
        word = " ";
    };
    for (const char c : text) {
        const auto u = static_cast<unsigned char>(c);
        if (std::isalnum(u)) {
            word += static_cast<char>(std::tolower(u));
        } else {
            add_word();
        }
    }
    add_word();
    return v;
}

}  // namespace

int main(int argc, char** argv) {
    const std::array<std::string, 6> notes{
        "Reset your password from the account settings page.",
        "Refunds are paid within five working days.",
        "The office is closed on public holidays.",
        "Export your data as a CSV file from the reports page.",
        "Contact support to change the email address of your account.",
        "Invoices are sent on the first day of each month.",
    };
    vecindex::Index index({.dimensions = dimensions});
    for (std::size_t i = 0; i < notes.size(); ++i) index.add(i, embed(notes[i]));

    const std::string question = argc > 1 ? argv[1] : "How do I reset my password?";
    std::cout << question << "\n\n" << std::fixed << std::setprecision(2);
    try {
        for (const vecindex::Match& m : index.search(embed(question), 3)) {
            std::cout << "  " << 1 - m.distance << "  " << notes[m.id] << '\n';
        }
    } catch (const std::invalid_argument&) {
        std::cout << "Please type a question with a word of four letters or more.\n";
        return 1;
    }
}
