#pragma once
#include "Halide.h"
#include <vector>
#include <utility>

// Bind the identical stage prefix once, preserving every binding and its order.
inline Halide::Expr packed_outputs(Halide::Expr column, std::vector<Halide::Expr> outputs,
                                   Halide::Expr root) {
  using namespace Halide;
  std::vector<std::pair<std::string, Expr>> lets;
  while (auto l=root.as<Internal::Let>()) { lets.emplace_back(l->name,l->value);root=l->body; }
  for (auto &e:outputs) {
    auto cast=e.as<Internal::Cast>();Expr body=cast?cast->value:e;
    for (const auto &binding:lets) {
      auto l=body.as<Internal::Let>();
      if (!l || l->name!=binding.first || !l->value.same_as(binding.second)) break;
      body=l->body;
    }
    e=cast?Internal::Cast::make(cast->type,body):body;
  }
  Expr packed=mux(column,outputs);
  for (auto i=lets.rbegin();i!=lets.rend();++i) packed=Internal::Let::make(i->first,i->second,packed);
  return packed;
}
