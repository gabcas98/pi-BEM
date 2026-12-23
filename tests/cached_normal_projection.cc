// The projection along the normals onto a face (CachedNormalToMeshProjection
// Manifold) where its line misses the face: the midpoint of two points on
// the inner circle of a plane ring lies in the hole, and the library would
// return the origin. The new point has to be the closest one of the ring, on
// the circle; where the line meets the ring, the intersection.

#include <BRepBuilderAPI_MakeEdge.hxx>
#include <BRepBuilderAPI_MakeFace.hxx>
#include <BRepBuilderAPI_MakeWire.hxx>
#include <TopoDS.hxx>
#include <TopoDS_Face.hxx>
#include <gp_Ax2.hxx>
#include <gp_Circ.hxx>
#include <gp_Dir.hxx>
#include <gp_Pln.hxx>
#include <gp_Pnt.hxx>

#include "cached_normal_projection_manifold.h"
#include "tests.h"

int
main()
{
  initlog();
  // The ring of radii 1 and 2 in the plane z = 1, about (5, 0, 1).
  const gp_Ax2 axes(gp_Pnt(5, 0, 1), gp_Dir(0, 0, 1));
  const auto   circle = [&](const double radius) {
    return BRepBuilderAPI_MakeWire(
             BRepBuilderAPI_MakeEdge(gp_Circ(axes, radius)).Edge())
      .Wire();
  };
  BRepBuilderAPI_MakeFace ring(gp_Pln(gp_Pnt(5, 0, 1), gp_Dir(0, 0, 1)),
                               circle(2.));
  ring.Add(TopoDS::Wire(circle(1.).Reversed()));
  const CachedNormalToMeshProjectionManifold manifold(ring.Face(), 1e-10);

  const auto on_circle = [](const double radius, const double degrees) {
    const double angle = degrees * numbers::PI / 180.;
    return Point<3>(5 + radius * std::cos(angle), radius * std::sin(angle), 1);
  };
  const auto midpoint = [&](const Point<3> &a, const Point<3> &b) {
    const std::vector<Point<3>> points  = {a, b};
    const std::vector<double>   weights = {0.5, 0.5};
    return manifold.get_new_point(make_array_view(points),
                                  make_array_view(weights));
  };

  // The line meets the ring.
  const Point<3> inside = midpoint(on_circle(1.5, 0), on_circle(1.5, 20));
  AssertThrow(inside.distance(Point<3>(
                0.5 * (on_circle(1.5, 0) + Tensor<1, 3>(on_circle(1.5, 20))))) <
                1e-9,
              ExcMessage("The intersection is wrong."));
  AssertThrow(CachedNormalToMeshProjectionManifold::n_corrected() == 0,
              ExcMessage("An intersection was replaced."));
  deallog << "Intersection: OK" << std::endl;

  // The line passes through the hole.
  const Point<3> rim = midpoint(on_circle(1., 0), on_circle(1., 60));
  AssertThrow(rim.distance(on_circle(1., 30)) < 1e-6,
              ExcMessage("The new point is not the closest one."));
  AssertThrow(CachedNormalToMeshProjectionManifold::n_corrected() == 1,
              ExcMessage("The correction was not counted."));
  deallog << "Line through the hole: OK" << std::endl;
}
